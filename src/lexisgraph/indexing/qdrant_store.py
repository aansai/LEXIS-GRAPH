import threading
import uuid
from contextlib import contextmanager

import logfire
import numpy as np
from grpc import RpcError, StatusCode
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException

from lexisgraph.core.config import Settings, get_settings
from lexisgraph.ingestion.registry import ID_PATTERN


VISUAL_VECTOR = "visual"
DENSE_VECTOR = "dense"
BM25_VECTOR = "bm25"
VISUAL_SIZE = 320
DENSE_SIZE = 1024
MAX_VISUAL_ROWS = 4096
CLIENT_TIMEOUT_SECONDS = 60


POINT_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "https://lexisgraph.local/page-points")

_UNAVAILABLE_MESSAGE = (
    "Qdrant is not reachable. Is the container running? (docker compose up -d)"
)


class QdrantUnavailableError(RuntimeError): ...
class PointNotFoundError(LookupError): ...


_client: QdrantClient | None = None
_lock = threading.Lock()


@contextmanager
def _plain_errors():
    try:
        yield
    except ResponseHandlingException as error:
        raise QdrantUnavailableError(_UNAVAILABLE_MESSAGE) from error
    except RpcError as error:
        if error.code() in (StatusCode.UNAVAILABLE, StatusCode.DEADLINE_EXCEEDED):
            raise QdrantUnavailableError(_UNAVAILABLE_MESSAGE) from error
        raise


def _check_existing_collection(client: QdrantClient, name: str) -> None:
    params = client.get_collection(name).config.params
    vectors = params.vectors if isinstance(params.vectors, dict) else {}
    visual = vectors.get(VISUAL_VECTOR)
    dense = vectors.get(DENSE_VECTOR)
    sparse = params.sparse_vectors or {}

    is_valid = (
        visual is not None
        and visual.size == VISUAL_SIZE
        and visual.multivector_config is not None
        and visual.multivector_config.comparator == models.MultiVectorComparator.MAX_SIM
        and visual.hnsw_config is not None
        and visual.hnsw_config.m == 0
        and dense is not None
        and dense.size == DENSE_SIZE
        and BM25_VECTOR in sparse
    )
    if not is_valid:
        raise RuntimeError(
            f"Collection '{name}' already exists with a different setup. "
            "Delete it, or change QDRANT_COLLECTION in .env"
        )


def make_point_id(document_id: str, page_number: int) -> str:
    if not isinstance(document_id, str) or not ID_PATTERN.fullmatch(document_id):
        raise ValueError(
            "document_id may only have letters, digits, - and _ (max 128)"
        )
    if (
        not isinstance(page_number, int)
        or isinstance(page_number, bool)
        or page_number < 1
    ):
        raise ValueError("page_number must be a whole number, 1 or more")

    point_id = uuid.uuid5(POINT_NAMESPACE, f"{document_id}:{page_number}")
    return str(point_id)


def _check_ids(tenant_id: str, document_id: str, page_number: int) -> str:
    if not isinstance(tenant_id, str) or not ID_PATTERN.fullmatch(tenant_id):
        raise ValueError(
            "tenant_id may only have letters, digits, - and _ (max 128)"
        )
    return make_point_id(document_id, page_number)


def _check_visual(vectors) -> list[list[float]]:
    try:
        array = np.asarray(vectors, dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise ValueError("Visual vectors must be a list of equal-length rows") from error

    if array.ndim != 2 or array.shape[1] != VISUAL_SIZE:
        raise ValueError(
            f"Visual vectors must have shape (rows, {VISUAL_SIZE}). Got {array.shape}"
        )
    if not 1 <= array.shape[0] <= MAX_VISUAL_ROWS:
        raise ValueError(
            f"Number of visual vectors must be between 1 and {MAX_VISUAL_ROWS}. "
            f"Got {array.shape[0]}"
        )
    if not np.isfinite(array).all():
        raise ValueError("The visual vectors contain NaN or infinity")
    return array.tolist()


def _existing_tenant(client: QdrantClient, name: str, point_id: str) -> str | None:
    records = client.retrieve(
        collection_name=name,
        ids=[point_id],
        with_payload=["tenant_id"],
        with_vectors=False,
    )
    if not records:
        return None
    return (records[0].payload or {}).get("tenant_id")


def get_qdrant_client(settings: Settings | None = None) -> QdrantClient:
    global _client
    with _lock:
        if _client is not None:
            return _client

        settings = settings or get_settings()
        client = QdrantClient(
            url=settings.qdrant_url,
            grpc_port=settings.qdrant_grpc_port,
            prefer_grpc=settings.qdrant_prefer_grpc,
            timeout=CLIENT_TIMEOUT_SECONDS,
        )

        with _plain_errors():
            try:
                client.get_collections()
            except BaseException:
                client.close()
                raise

        _client = client
        logfire.info(
            "qdrant connected",
            url=settings.qdrant_url,
            grpc=settings.qdrant_prefer_grpc,
        )
        return _client


def create_collection(settings: Settings | None = None) -> bool:
    settings = settings or get_settings()
    client = get_qdrant_client(settings)
    name = settings.qdrant_collection

    with _plain_errors():
        if client.collection_exists(name):
            _check_existing_collection(client, name)
            return False

        client.create_collection(
            collection_name=name,
            vectors_config={
                VISUAL_VECTOR: models.VectorParams(
                    size=VISUAL_SIZE,
                    distance=models.Distance.COSINE,
                    multivector_config=models.MultiVectorConfig(
                        comparator=models.MultiVectorComparator.MAX_SIM
                    ),
                    hnsw_config=models.HnswConfigDiff(m=0),
                ),
                DENSE_VECTOR: models.VectorParams(
                    size=DENSE_SIZE, distance=models.Distance.COSINE
                ),
            },
            sparse_vectors_config={
                BM25_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )
        logfire.info("qdrant collection created", collection=name)
        return True


def create_payload_indexes(settings: Settings | None = None) -> None:
    settings = settings or get_settings()
    client = get_qdrant_client(settings)
    name = settings.qdrant_collection

    with _plain_errors():
        client.create_payload_index(
            collection_name=name,
            field_name="tenant_id",
            field_schema=models.KeywordIndexParams(
                type=models.KeywordIndexType.KEYWORD,
                is_tenant=True,
            ),
        )
        for field in ("document_id", "page_type"):
            client.create_payload_index(
                collection_name=name,
                field_name=field,
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
    logfire.info("qdrant payload indexes created", collection=name)


def save_visual_vectors(
    tenant_id: str,
    document_id: str,
    page_number: int,
    vectors,
    *,
    image_path: str | None = None,
    page_type: str | None = None,
    settings: Settings | None = None,
) -> str:
    settings = settings or get_settings()
    point_id = _check_ids(tenant_id, document_id, page_number)
    rows = _check_visual(vectors)

    payload = {
        "tenant_id": tenant_id,
        "document_id": document_id,
        "page_number": page_number,
    }
    if image_path is not None:
        payload["image_path"] = image_path

    client = get_qdrant_client(settings)
    name = settings.qdrant_collection

    with _plain_errors():
        owner = _existing_tenant(client, name, point_id)
        is_update = owner is not None

        if owner is None:
            payload["page_type"] = page_type or "unknown"
            client.upsert(
                collection_name=name,
                points=[
                    models.PointStruct(
                        id=point_id, vector={VISUAL_VECTOR: rows}, payload=payload
                    )
                ],
            )
        else:
            if owner != tenant_id:
                raise ValueError("This page belongs to another tenant")
            if page_type:
                payload["page_type"] = page_type
            client.update_vectors(
                collection_name=name,
                points=[models.PointVectors(id=point_id, vector={VISUAL_VECTOR: rows})],
            )
            client.set_payload(
                collection_name=name, payload=payload, points=[point_id]
            )

        logfire.info(
            "qdrant visual vectors saved",
            document_id=document_id,
            page_number=page_number,
            n_vectors=len(rows),
            updated=is_update,
        )
    return point_id


def save_text_vectors(
    tenant_id: str,
    document_id: str,
    page_number: int,
    dense,
    sparse: models.SparseVector,
    *,
    page_type: str | None = None,
    settings: Settings | None = None,
) -> str:
    settings = settings or get_settings()
    point_id = _check_ids(tenant_id, document_id, page_number)

    dense_array = np.asarray(dense, dtype=np.float32)
    if dense_array.shape != (DENSE_SIZE,) or not np.isfinite(dense_array).all():
        raise ValueError(f"The dense vector must have {DENSE_SIZE} finite numbers")

    indices = list(sparse.indices)
    values = list(sparse.values)
    if len(indices) != len(values):
        raise ValueError("The sparse vector needs the same number of indices and values")
    if len(set(indices)) != len(indices):
        raise ValueError("The sparse vector has a repeated index")
    if any(index < 0 for index in indices):
        raise ValueError("The sparse vector has a negative index")
    if not np.isfinite(np.asarray(values, dtype=np.float32)).all():
        raise ValueError("The sparse vector has NaN or infinity")

    client = get_qdrant_client(settings)
    name = settings.qdrant_collection

    with _plain_errors():
        owner = _existing_tenant(client, name, point_id)
        if owner is None or owner != tenant_id:
            raise PointNotFoundError(
                "This page has no point yet. Save the visual vectors of the page first."
            )

        client.update_vectors(
            collection_name=name,
            points=[
                models.PointVectors(
                    id=point_id,
                    vector={DENSE_VECTOR: dense_array.tolist(), BM25_VECTOR: sparse},
                )
            ],
        )
        if page_type:
            client.set_payload(
                collection_name=name,
                payload={"page_type": page_type},
                points=[point_id],
            )
        logfire.info(
            "qdrant text vectors saved",
            document_id=document_id,
            page_number=page_number,
            n_terms=len(indices),
        )
    return point_id