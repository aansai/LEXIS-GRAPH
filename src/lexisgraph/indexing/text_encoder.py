import threading
import time
from pathlib import Path

import logfire
import numpy as np
from fastembed.sparse.bm25 import Bm25
from qdrant_client import models

from lexisgraph.core.config import Settings, get_settings
from lexisgraph.core.llm import post_to_server
from lexisgraph.core.model_registry import ServerName, ServerOfflineError, ServerRequestError
from lexisgraph.core.schemas import PageUnderstanding
from lexisgraph.indexing.qdrant_store import DENSE_SIZE


EMBEDDINGS_PATH = "/v1/embeddings"
EMBED_TIMEOUT_SECONDS = 120.0
EMBED_BATCH_SIZE = 16
MAX_TEXT_CHARS = 20_000
MAX_RETRY_WAIT_SECONDS = 30.0
MAX_BM25_CHARS = 500_000
MAX_BM25_MODELS = 4
BM25_MODEL_NAME = "Qdrant/bm25"
BM25_K = 1.2
BM25_B = 0.75


class Bm25UnavailableError(RuntimeError):
    pass


_bm25_models: dict[tuple[str, float, str], Bm25] = {}
_bm25_lock = threading.Lock()


def _get_bm25(settings: Settings) -> Bm25:
    model_dir = str(settings.bm25_model_dir) if settings.bm25_model_dir else ""
    key = (settings.bm25_language, settings.bm25_avg_len, model_dir)

    with _bm25_lock:
        cached = _bm25_models.get(key)
        if cached is not None:
            return cached
        # FastEmbed stays silent when this file is missing (it just uses no stop words),
        # so we check ourselves.
        if model_dir:
            word_list = Path(model_dir) / f"{settings.bm25_language}.txt"
            if not word_list.is_file():
                raise Bm25UnavailableError(
                    f"BM25_MODEL_DIR has no {settings.bm25_language}.txt word list: {model_dir}"
                )
        try:
            model = Bm25(
                BM25_MODEL_NAME,
                k=BM25_K,
                b=BM25_B,
                avg_len=settings.bm25_avg_len,
                language=settings.bm25_language,
                specific_model_path=model_dir or None,
            )
        except Exception as error:
            raise Bm25UnavailableError(
                "Could not load the BM25 word list. Check the internet connection, "
                "or set BM25_MODEL_DIR to a folder that has english.txt. ("
                + type(error).__name__
                + ")"
            ) from error

        if len(_bm25_models) >= MAX_BM25_MODELS:
            _bm25_models.clear()
        _bm25_models[key] = model
        return model


def _post_with_retry(body: dict, settings: Settings) -> tuple[dict, int]:
    attempts = 0
    while True:
        attempts += 1
        try:
            reply = post_to_server(
                ServerName.EMBEDDING,
                EMBEDDINGS_PATH,
                body,
                timeout=EMBED_TIMEOUT_SECONDS,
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
                "embedding server offline, will retry",
                attempt=attempts,
                wait_seconds=wait,
                error_type=type(error).__name__,
            )
            time.sleep(wait)
        # ServerRequestError is not caught on purpose: a bad key or bad request
        # would fail the same way again.


def _read_embeddings(reply: dict, expected: int) -> np.ndarray:
    try:
        items = sorted(reply["data"], key=lambda item: item["index"])
        array = np.asarray([item["embedding"] for item in items], dtype=np.float32)
    except (KeyError, TypeError, ValueError) as error:
        raise ServerRequestError(
            "The embedding server sent an answer in an unexpected form"
        ) from error

    if array.shape != (expected, DENSE_SIZE):
        raise ServerRequestError(
            f"Expected {expected} embeddings of {DENSE_SIZE} numbers, "
            f"got shape {tuple(array.shape)}. "
            "Check that Server 2 serves Qwen3-Embedding-0.6B."
        )
    if not np.isfinite(array).all():
        raise ServerRequestError("The embedding server returned NaN or infinite numbers")
    return array


def _to_sparse(embedding) -> models.SparseVector:
    return models.SparseVector(
        indices=[int(index) for index in embedding.indices],
        values=[float(value) for value in embedding.values],
    )


def embed_texts(
    texts: list[str], *, is_query: bool = False, settings: Settings | None = None
) -> np.ndarray:
    settings = settings or get_settings()

    if not isinstance(texts, list) or not all(isinstance(text, str) for text in texts):
        raise ValueError("texts must be a list of text")

    cleaned: list[str] = []
    cut = 0
    for position, text in enumerate(texts):
        text = text.strip()
        if not text:
            raise ValueError(f"Text number {position} is empty")
        if len(text) > MAX_TEXT_CHARS:
            text = text[:MAX_TEXT_CHARS]
            cut += 1
        if is_query:
            text = f"Instruct: {settings.embed_query_instruction}\nQuery:{text}"
        cleaned.append(text)

    if not cleaned:
        return np.zeros((0, DENSE_SIZE), dtype=np.float32)

    if cut > 0:
        logfire.warn(
            "long texts were cut before embedding",
            n_cut=cut,
            max_chars=MAX_TEXT_CHARS,
        )

    start = time.perf_counter()
    with logfire.span(
        "embed texts", n_texts=len(cleaned), is_query=is_query
    ) as span:
        parts: list[np.ndarray] = []
        total_attempts = 0
        for first in range(0, len(cleaned), EMBED_BATCH_SIZE):
            batch = cleaned[first : first + EMBED_BATCH_SIZE]
            body = {"model": settings.embedding.name, "input": batch}
            reply, attempts = _post_with_retry(body, settings)
            parts.append(_read_embeddings(reply, len(batch)))
            total_attempts += attempts
        span.set_attribute("seconds", round(time.perf_counter() - start, 3))
        span.set_attribute("attempts", total_attempts)

    return np.concatenate(parts)


def make_bm25_document_vector(
    text: str, *, settings: Settings | None = None
) -> models.SparseVector:
    settings = settings or get_settings()

    if not isinstance(text, str):
        raise ValueError("text must be text")
    if len(text) > MAX_BM25_CHARS:
        raise ValueError(
            f"The text is too long for BM25 (limit {MAX_BM25_CHARS} characters)"
        )

    model = _get_bm25(settings)
    with logfire.span("bm25 document vector", n_chars=len(text)) as span:
        embedding = next(iter(model.embed([text])))
        vector = _to_sparse(embedding)
        span.set_attribute("n_terms", len(vector.indices))
    return vector


def make_bm25_query_vector(
    text: str, *, settings: Settings | None = None
) -> models.SparseVector:
    settings = settings or get_settings()

    if not isinstance(text, str):
        raise ValueError("text must be text")
    if len(text) > MAX_BM25_CHARS:
        raise ValueError(
            f"The text is too long for BM25 (limit {MAX_BM25_CHARS} characters)"
        )

    model = _get_bm25(settings)
    # query_embed gives every term weight 1.0 (embed() is for the page side only).
    embedding = next(iter(model.query_embed(text)))
    vector = _to_sparse(embedding)
    logfire.debug("bm25 query vector", n_terms=len(vector.indices))
    return vector


def build_page_search_text(page: PageUnderstanding) -> str:
    parts = [page.text, *page.tables, page.chart_summary or ""]
    return "\n\n".join(part.strip() for part in parts if part and part.strip())

