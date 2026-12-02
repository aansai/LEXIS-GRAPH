import os
from pathlib import Path
import pytest
from pydantic import SecretStr
from lexisgraph.core.config import ModelServer, Settings, TenantKey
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
