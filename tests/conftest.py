import os
from pathlib import Path
import pytest
from pydantic import SecretStr
from lexisgraph.core.config import ModelServer, Settings, TenantKey
from collections.abc import Iterator


os.environ["LOGFIRE_IGNORE_NO_CONFIG"] = "1"

OUTSIDE_PREFIXES = ("LANGSMITH_", "LANGCHAIN_", "LANGFUSE_", "LOGFIRE_")


@pytest.fixture
def sample_pdf_path() -> Path:
    path = Path(__file__).parent / "fixtures" / "sample.pdf"
    if not path.is_file():
        pytest.fail(f"Sample PDF is missing. Add it to: {path}")
    return path


@pytest.fixture
def test_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    for key in list(os.environ):
        if key.startswith(OUTSIDE_PREFIXES):
            monkeypatch.delenv(key)
    fake_key = "test-only-fake-key-000000"
    settings = Settings(
        _env_file=None,
        environment="test",
        qdrant_url="http://localhost:6333",
        neo4j_uri="bolt://localhost:7687",
        neo4j_user="neo4j",
        neo4j_password=SecretStr("test-password"),
        postgres_url=None,
        admin_api_key=SecretStr(fake_key),
        tenant_api_keys=[
            TenantKey(tenant_id="tenant_test", api_key=fake_key + "-t")
        ],
        vlm=ModelServer(name="test-vlm", api_key=fake_key),
        retriever=ModelServer(name="test-retriever", api_key=fake_key),
        embedding=ModelServer(name="test-embedding", api_key=fake_key),
        storage_root=tmp_path / "data",
        logfire_token=None,
        langsmith_tracing=False,
        langsmith_api_key=None,
        langsmith_project="lexisgraph-test",
        langsmith_endpoint=None,
        langsmith_hide_inputs=True,
        langsmith_hide_outputs=True,
        langfuse_public_key=None,
        langfuse_secret_key=None,
        langfuse_base_url="https://cloud.langfuse.com",
    )
    return settings


@pytest.fixture
def neo4j_settings(tmp_path: Path) -> Iterator[Settings]:
    from pydantic import ValidationError

    from lexisgraph.core.config import get_settings
    from lexisgraph.graph import client

    try:
        real = get_settings()
    except ValidationError:
        pytest.skip("Real settings are not available. Fill in .env to run the Neo4j tests.")

    settings = real.model_copy(
        update={"environment": "test", "storage_root": tmp_path / "data"}
    )

    client.close_neo4j_driver()
    try:
        client.get_neo4j_driver(settings)
    except client.Neo4jUnavailableError as error:
        pytest.skip(f"Neo4j is not running: {error}")

    yield settings

    # Delete only the test data. Real data never has a tenant id that starts with test_.
    client.run_cypher(
        "MATCH (n) WHERE n.tenant_id STARTS WITH 'test_' DETACH DELETE n",
        settings=settings,
    )
    client.close_neo4j_driver()

@pytest.fixture
def qdrant_settings(test_settings: Settings, monkeypatch) -> Settings:
    import uuid

    from lexisgraph.indexing import qdrant_store

    settings = test_settings.model_copy(
        update={"qdrant_collection": f"test_{uuid.uuid4().hex[:10]}"}
    )
    monkeypatch.setattr(qdrant_store, "_client", None)
    try:
        client = qdrant_store.get_qdrant_client(settings)
    except qdrant_store.QdrantUnavailableError as error:
        pytest.skip(f"Qdrant is not running: {error}")
    yield settings
    if client.collection_exists(settings.qdrant_collection):
        client.delete_collection(settings.qdrant_collection)
    client.close()
    monkeypatch.setattr(qdrant_store, "_client", None)