from argparse import Namespace
import threading
import uuid
from contextlib import contextmanager
from uuid import uuid5, NAMESPACE_URL
import logfire
import numpy as np
from grpc import RpcError, StatusCode
from openai.types.responses import namespace_tool
from opentelemetry.trace.status import Status
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException

from lexisgraph.core.config import Settings, get_settings
from lexisgraph.ingestion.registry import ID_PATTERN


VISUAL_VECTOR = "visual"
DENSE_VECTOR = "dense"
BM25_VECTOR = "bm25"
VISUAL_SIZE = 320          # numbers in one visual vector
DENSE_SIZE = 1024          # numbers in the dense vector
MAX_VISUAL_ROWS = 4096     # most vectors we accept for one page (safety limit)
CLIENT_TIMEOUT_SECONDS = 60
POINT_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "https://lexisgraph.local/page-points")


class QdrantUnavailableError(RuntimeError): ...
class PointNotFoundError(LookupError): ...


_client: QdrantClient | None = None
_lock = threading.Lock()


@contextmanager()
def _plain_errors():
	try:
		yield
	except ResponseHandlingException  as error:
		raise QdrantUnavailableError(
			"Qdrant is not reachable. Is the container running? (docker compose up -d)"
			) from error
	except RpcError as error:
		if error.code(
			StatusCode.UNAVAILABLE,
		    StatusCode.DEADLINE_EXCEEDED
			):
			raise QdrantUnavailableError(
				"Qdrant is not reachable. Is the container running? (docker compose up -d)"
			) from error


def _check_existing_collection(client, name):
	params = client.get_collection(name).config.params
	vectors = params.vector
	visual = vectors.get("visual")
	dense = vectors.get("dense")
	sparse = params.sparse_vecore or {}
	is_valid = (
		visual is not None
        and visual.size == 320
        and visual.multivector_config.comparator == models.MultiVectorComparator.MAX_SIM
        and visual.hnsw_config.m == 0
        and dense is not None
        and dense.size == 1024
        and "bm25" in sparse
	)
	if not is_valid:
		raise RuntimeError(
			f"Collection '{name}' already exists with a different setup. "
            "Delete it, or change QDRANT_COLLECTION in .env"
		)


def make_point_id(document_id, page_number):
	if not isinstance(page_number,int) or isinstance(page_number,bool) or page_number < 1:
		raise ValueError(
			f"Invalid page_number: {page_number}"
		)
	point_id = uuid5(
		NAMESPACE_URL,
		f"lexisgraph:{document_id}:{page_number}"
	)
	return str(point_id)


def _check_ids(tenant_id, document_id, page_number):
	if not isinstance(tenant_id,str) or not  ID_PATTERN.fullmatch(tenant_id):
		raise ValueError(
			"tenant_id may only have letters, digits, - and _ (max 128)"
		)
	return make_point_id(document_id, page_number)


def _check_visual(vectors):
	array = np.asarray(vectors,dtype=np.float32)
	if array.ndim != 2 or array.shape[1] != 320:
		raise ValueError(
			f"Visual vectors must have shape (rows, 320). Got {array.shape}"
		)
	if not 1 <= array.shape[0] <= MAX_VISUAL_ROWS:
		raise ValueError(
			f"Number of visual vectors must be between 1 and {MAX_VISUAL_ROWS}. "
            f"Got {array.shape[0]}"
		)
	if not np.isfinite(array).all():
		raise ValueError(
			"The Visual Encoder contain NaN or Infinity"
		)
	return array.tolist()

		



