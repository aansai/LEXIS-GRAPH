import base64
import io
import re
import threading
import time

import httpx
import logfire
from langsmith import traceable
from langsmith.wrappers import wrap_openai
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, Timeout
from PIL import Image, UnidentifiedImageError

from lexisgraph.core.config import Settings, get_settings
from lexisgraph.core.model_registry import (
    ServerName,
    ServerOfflineError,
    ServerRequestError,
    get_server_address,
)
from lexisgraph.core.observability import setup_logfire


CLIENT_TIMEOUT = Timeout(connect=10.0, read=300.0, write=60.0, pool=10.0)
PATH_PATTERN = re.compile(r"/[A-Za-z0-9_\-/]*")
MIME_TYPES = {"PNG": "image/png", "JPEG": "image/jpeg"}

_clients: dict[tuple[str, str], OpenAI] = {}
_clients_lock = threading.Lock()


def _explain_status(server: str | ServerName, status: int | None, detail: str) -> Exception:
    name = ServerName(server).value
    if status in (401, 403):
        return ServerRequestError(
            f"The {name} server refused the key. "
            "Check the key in .env and in the Colab notebook."
        )
    if status is not None and status >= 500:
        return ServerOfflineError(
            f"The {name} GPU server is not answering (error {status}). "
            "The Colab session may have stopped."
        )
    if status is None:
        return ServerRequestError(f"The {name} server request failed: {detail[:300]}")
    return ServerRequestError(
        f"The {name} server rejected the request (error {status}): {detail[:300]}"
    )


def _explain_error(server: str | ServerName, error: Exception) -> Exception:
    name = ServerName(server).value
    if isinstance(error, (APIConnectionError, APITimeoutError, httpx.TransportError)):
        return ServerOfflineError(
            f"The {name} GPU server is offline or too slow. "
            "Check the Colab session and paste the URL again."
        )
    return _explain_status(server, getattr(error, "status_code", None), str(error))


def _build_client(server: str | ServerName) -> OpenAI:
    address = get_server_address(server)
    key_text = address.api_key.get_secret_value()
    cache_key = (address.url, key_text)
    with _clients_lock:
        if cache_key in _clients:
            return _clients[cache_key]
        if len(_clients) >= 6:
            _clients.clear()
        client = wrap_openai(
            OpenAI(
                base_url=f"{address.url}/v1",
                api_key=key_text,
                timeout=CLIENT_TIMEOUT,
                max_retries=1,
            )
        )
        _clients[cache_key] = client
        return client


def get_vlm_client() -> OpenAI:
    return _build_client(ServerName.VLM)


def get_embedding_client() -> OpenAI:
    return _build_client(ServerName.EMBEDDING)


def image_to_data_url(image: bytes, *, max_side: int = 1568, image_format: str = "PNG") -> str:
    if not image:
        raise ValueError("The image is empty")
    image_format = image_format.upper()
    if image_format not in MIME_TYPES:
        raise ValueError("image_format must be PNG or JPEG")

    try:
        picture = Image.open(io.BytesIO(image))
        picture = picture.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("The file is not a valid image") from error

    picture.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)  # changes in place
    buffer = io.BytesIO()
    picture.save(buffer, format=image_format)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:{MIME_TYPES[image_format]};base64,{encoded}"


def call_vlm(
    prompt: str,
    images: list[bytes] | None = None,
    *,
    system: str | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    response_format: dict | None = None,
    settings: Settings | None = None,
) -> str:
    if settings is None:
        settings = get_settings()
    setup_logfire(settings)
    if not prompt or not prompt.strip():
        raise ValueError("Prompt is empty")

    images = list(images or [])
    content: list[dict] = [{"type": "text", "text": prompt}]
    for image in images:
        content.append(
            {"type": "image_url", "image_url": {"url": image_to_data_url(image)}}
        )

    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": content})

    model = settings.vlm.name
    request = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if response_format is not None:
        request["response_format"] = response_format

    client = get_vlm_client()
    start = time.perf_counter()
    with logfire.span(
        "vlm call", model=model, n_images=len(images), prompt_chars=len(prompt)
    ) as span:
        try:
            result = client.chat.completions.create(**request)
        except (APIConnectionError, APITimeoutError, APIStatusError) as error:
            span.set_attribute("failed", type(error).__name__)
            raise _explain_error(ServerName.VLM, error) from error
        finally:
            span.set_attribute("seconds", round(time.perf_counter() - start, 3))

        if not result.choices:
            raise ServerRequestError("The vlm server returned no answer")
        choice = result.choices[0]
        span.set_attribute("finish_reason", choice.finish_reason)
        if result.usage is not None:
            span.set_attribute("prompt_tokens", result.usage.prompt_tokens)
            span.set_attribute("completion_tokens", result.usage.completion_tokens)

    text = choice.message.content
    if text is None or not text.strip():
        raise ServerRequestError("The vlm server returned an empty answer")
    return text


@traceable(run_type="tool", name="post_to_server")
def post_to_server(
    server: str | ServerName, path: str, payload: dict, *, timeout: float = 120.0
) -> dict:
    name = ServerName(server)
    if not PATH_PATTERN.fullmatch(path) or "//" in path:
        raise ValueError("The path must look like /pooling or /v1/embeddings")

    address = get_server_address(name)
    setup_logfire(get_settings())  # moved before the timer starts
    start = time.perf_counter()
    with logfire.span("server request", server=name.value, path=path) as span:
        try:
            response = httpx.post(
                f"{address.url}{path}",  # path already starts with "/"
                json=payload,
                headers={"Authorization": f"Bearer {address.api_key.get_secret_value()}"},
                timeout=timeout,
                follow_redirects=False,
            )
        except httpx.HTTPError as error:
            span.set_attribute("failed", type(error).__name__)
            raise _explain_error(name, error) from error
        finally:
            span.set_attribute("seconds", round(time.perf_counter() - start, 3))

        span.set_attribute("status", response.status_code)
        if response.status_code >= 400:
            raise _explain_status(name, response.status_code, response.text)

    try:
        output = response.json()
    except ValueError:
        raise ServerRequestError(f"The {name.value} server did not return JSON") from None
    if not isinstance(output, dict):
        raise ServerRequestError(f"The {name.value} server returned an unexpected answer")
    return output