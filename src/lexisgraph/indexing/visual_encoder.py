import time
from typing import Any

import logfire
import numpy as np
from PIL import Image

from lexisgraph.core.config import Settings, get_settings
from lexisgraph.core.llm import image_to_data_url, post_to_server
from lexisgraph.core.model_registry import ServerName, ServerOfflineError, ServerRequestError
from lexisgraph.indexing.qdrant_store import VISUAL_SIZE


POOLING_PATH = "/pooling"
ENCODE_TIMEOUT_SECONDS = 180.0
MAX_QUERY_CHARS = 2000
MAX_RETRY_WAIT_SECONDS = 30.0
IMAGE_PROMPT = "Describe the image."


def _post_with_retry(body: dict[str, Any], settings: Settings) -> tuple[dict[str, Any], int]:
    attempts = 0
    while True:
        attempts += 1
        try:
            reply = post_to_server(
                ServerName.RETRIEVER,
                POOLING_PATH,
                body,
                timeout=ENCODE_TIMEOUT_SECONDS,
            )
            return reply, attempts
        except ServerOfflineError as error:
            if attempts > settings.encode_retries:
                raise
            wait = min(
                settings.encode_retry_delay_seconds * 2 ** (attempts - 1),
                MAX_RETRY_WAIT_SECONDS,
            )
            logfire.warn(
                "retriever server offline, retrying",
                attempt=attempts,
                wait_seconds=wait,
                error=str(error),
            )
            time.sleep(wait)


def _read_vectors(reply: dict[str, Any]) -> np.ndarray:
    try:
        raw = reply["data"][0]["data"]
        array = np.asarray(raw, dtype=np.float32)
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise ServerRequestError(
            "The retriever server sent an answer in an unexpected form"
        ) from error
    if array.ndim == 1:
        raise ServerRequestError(
            'The server sent one flat vector. Try adding "task": "token_embed" '
            "to the request body"
        )
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] != VISUAL_SIZE:
        raise ServerRequestError(
            f"Expected vectors of shape (rows, {VISUAL_SIZE}). Got {array.shape}"
        )
    if not np.isfinite(array).all():
        raise ServerRequestError("The retriever returned NaN or infinite numbers")
    return array


def encode_page_image(
    image: bytes | Image.Image,
    *,
    document_id: str | None = None,
    page_number: int | None = None,
    settings: Settings | None = None,
) -> np.ndarray:
    settings = settings or get_settings()
    body = {
        "model": settings.retriever.name,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_to_data_url(image)}},
                    {"type": "text", "text": IMAGE_PROMPT},
                ],
            }
        ],
    }
    started = time.perf_counter()
    with logfire.span(
        "encode page image", document_id=document_id, page_number=page_number
    ) as span:
        reply, attempts = _post_with_retry(body, settings)
        vectors = _read_vectors(reply)
        span.set_attribute("seconds", round(time.perf_counter() - started, 3))
        span.set_attribute("n_vectors", int(vectors.shape[0]))
        span.set_attribute("attempts", attempts)
    return vectors


def encode_query_text(text: str, *, settings: Settings | None = None) -> np.ndarray:
    settings = settings or get_settings()
    question = (text or "").strip()
    if not question:
        raise ValueError("The question is empty")
    if len(question) > MAX_QUERY_CHARS:
        raise ValueError(f"The question must be at most {MAX_QUERY_CHARS} characters")
    body = {"model": settings.retriever.name, "input": [question]}
    started = time.perf_counter()
    with logfire.span("encode query text", question_chars=len(question)) as span:
        reply, attempts = _post_with_retry(body, settings)
        vectors = _read_vectors(reply)
        span.set_attribute("seconds", round(time.perf_counter() - started, 3))
        span.set_attribute("n_vectors", int(vectors.shape[0]))
        span.set_attribute("attempts", attempts)
    return vectors