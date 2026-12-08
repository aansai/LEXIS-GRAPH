import numpy as np
from qdrant_client import models

from lexisgraph.indexing.qdrant_store import (
    create_collection,
    create_payload_indexes,
    get_qdrant_client,
    make_point_id,
    save_visual_vectors,
)


def test_collection_has_three_named_vectors(qdrant_settings):
    assert create_collection(settings=qdrant_settings) is True
    create_payload_indexes(settings=qdrant_settings)

    client = get_qdrant_client(qdrant_settings)
    info = client.get_collection(qdrant_settings.qdrant_collection)
    vectors = info.config.params.vectors
    sparse = info.config.params.sparse_vectors

    assert set(vectors) == {"visual", "dense"}
    assert set(sparse) == {"bm25"}
    assert vectors["visual"].size == 320
    assert vectors["dense"].size == 1024
    assert (
        vectors["visual"].multivector_config.comparator
        == models.MultiVectorComparator.MAX_SIM
    )
    assert vectors["visual"].hnsw_config.m == 0


def test_make_point_id_is_stable():
    first = make_point_id("doc_abc", 3)

    assert first == make_point_id("doc_abc", 3)
    assert first != make_point_id("doc_abc", 4)
    assert first != make_point_id("doc_xyz", 3)


def test_save_visual_vectors_keeps_payload(qdrant_settings):
    create_collection(settings=qdrant_settings)
    create_payload_indexes(settings=qdrant_settings)

    vectors = np.random.default_rng(0).normal(size=(12, 320)).astype("float32")
    point_id = save_visual_vectors(
        "test_tenant",
        "doc_abc",
        3,
        vectors,
        image_path="tenants/test_tenant/doc_abc/pages/page_0003.png",
        settings=qdrant_settings,
    )

    client = get_qdrant_client(qdrant_settings)
    (record,) = client.retrieve(
        collection_name=qdrant_settings.qdrant_collection,
        ids=[point_id],
        with_vectors=True,
    )

    assert record.payload["tenant_id"] == "test_tenant"
    assert record.payload["document_id"] == "doc_abc"
    assert record.payload["page_number"] == 3
    assert len(record.vector["visual"]) == 12