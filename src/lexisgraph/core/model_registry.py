import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal
from urllib.parse import urlsplit

import httpx
import logfire
from pydantic import SecretStr

from lexisgraph.core.config import Settings, get_settings
from lexisgraph.core.observability import setup_logfire


class ServerName(StrEnum):
    VLM = "vlm"
    RETRIEVER = "retriever"
    EMBEDDING = "embedding"


class ServerNotConfiguredError(RuntimeError): ...  # the address was never pasted
class ServerOfflineError(RuntimeError): ...        # the server does not answer
class ServerRequestError(RuntimeError): ...        # the server answered with an error


@dataclass(frozen=True)
class ServerAddress:
    url: str
    api_key: SecretStr


HealthStatus = Literal["up", "down"]
LOCAL_HOSTS = {"localhost", "127.0.0.1"}

_registry: dict[ServerName, ServerAddress] = {}
_lock = threading.Lock()


def _to_server_name(server: str | ServerName) -> ServerName:
    try:
        return ServerName(server)
    except ValueError:
        raise ValueError(f"Invalid server name: {server}") from None


def _clean_url(url: str, settings: Settings) -> str:
    url = url.strip().rstrip("/")
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()

    if scheme not in ("http", "https") or not host:
        raise ValueError("Invalid URL. Use HTTP or HTTPS.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Username and password are not allowed.")
    if parsed.path or parsed.query or parsed.fragment:
        raise ValueError("Enter only the base URL. Do not include /v1 or other paths.")

    if host in LOCAL_HOSTS:
        if settings.environment == "prod":
            raise ValueError("Localhost is not allowed in production.")
        return f"{scheme}://{parsed.netloc.lower()}"

    if scheme != "https":
        raise ValueError("HTTPS is required for external servers.")

    allowed = any(
        host == suffix.lower() or host.endswith("." + suffix.lower())
        for suffix in settings.model_server_allowed_suffixes
    )
    if not allowed:
        raise ValueError("This model server hostname is not allowed.")

    clean_url = f"https://{host}"
    if parsed.port is not None:
        clean_url += f":{parsed.port}"
    return clean_url


def set_server_address(
    server: str | ServerName,
    url: str,
    api_key: str | SecretStr | None = None,
    *,
    settings: Settings | None = None,
) -> None:
    if settings is None:
        settings = get_settings()
    setup_logfire(settings)  # safe to call many times, runs only once
    name = _to_server_name(server)
    clean = _clean_url(url, settings)

    if api_key is None:
        key = getattr(settings, name.value).api_key
    elif isinstance(api_key, SecretStr):
        key = api_key
    else:
        key = SecretStr(api_key)

    with _lock:
        _registry[name] = ServerAddress(url=clean, api_key=key)

    host = urlsplit(clean).hostname
    logfire.info("model server address saved", server=name.value, host=host)


def get_server_address(server: str | ServerName) -> ServerAddress:
    name = _to_server_name(server)
    with _lock:
        address = _registry.get(name)
    if address is None:
        raise ServerNotConfiguredError(
            f"The {name.value} server address is not set. "
            "Paste the Colab URLs on the Model Servers page."
        )
    return address


def check_server_health(
    server: str | ServerName,
    *,
    timeout: float = 5.0,
    settings: Settings | None = None,
) -> HealthStatus:
    name = _to_server_name(server)  # a wrong name is a coding mistake, so let it raise
    if settings is None:
        settings = get_settings()
    setup_logfire(settings)  # safe to call many times, runs only once

    started = time.perf_counter()
    status: HealthStatus = "down"
    reason = ""
    try:
        address = get_server_address(name)
        response = httpx.get(
            f"{address.url}/v1/models",
            headers={"Authorization": f"Bearer {address.api_key.get_secret_value()}"},
            timeout=timeout,
            follow_redirects=False,
        )
        if response.status_code != 200:
            reason = f"http {response.status_code}"
        else:
            data = response.json()["data"]
            if not isinstance(data, list):
                raise TypeError("Invalid model data")
            model_names = [item["id"] for item in data]
            expected_name = getattr(settings, name.value).name
            if expected_name in model_names:
                status = "up"
            else:
                reason = "wrong model: is the URL in the right slot?"
    except ServerNotConfiguredError:
        reason = "not set"
    except httpx.HTTPError as error:
        reason = type(error).__name__
    except (ValueError, KeyError, TypeError):
        reason = "unexpected answer"
    except Exception:
        reason = "unexpected error"
    finally:
        seconds = round(time.perf_counter() - started, 3)
        try:
            logfire.info(
                "model server health check",
                server=name.value,
                status=status,
                reason=reason,
                seconds=seconds,
            )
        except Exception:
            pass
    return status


def get_all_server_status(
    *, timeout: float = 5.0, settings: Settings | None = None
) -> dict[str, HealthStatus]:
    if settings is None:
        settings = get_settings()
    setup_logfire(settings)  # call it here first, before the threads start

    names = list[ServerName](ServerName)
    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        statuses = pool.map(
            lambda n: check_server_health(n, timeout=timeout, settings=settings),
            names,
        )
        return {n.value: status for n, status in zip(names, statuses)}