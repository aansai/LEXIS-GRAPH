from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelServer(BaseModel):
    name: str = Field(min_length=1)
    api_key: SecretStr = Field(min_length=16)


class TenantKey(BaseModel):
    tenant_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    api_key: SecretStr = Field(min_length=16)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        env_ignore_empty=True,
        extra="forbid",
        hide_input_in_errors=True,
        frozen=True,
    )

    environment: Literal["local", "test", "prod"] = "local"
    qdrant_url: str = "http://localhost:6333"
    qdrant_grpc_port: int = 6334
    qdrant_prefer_grpc: bool = True
    qdrant_collection: str = "lexisgraph_pages"
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr = Field(min_length=8)
    postgres_url: SecretStr | None = None
    admin_api_key: SecretStr = Field(min_length=16)
    tenant_api_keys: list[TenantKey] = Field(min_length=1)
    vlm: ModelServer
    retriever: ModelServer
    embedding: ModelServer
    storage_root: Path = Path("data")
    neo4j_database: str = "neo4j"
    max_pdf_mb: int = Field(default=50, ge=1, le=500)
    max_pdf_pages: int = Field(default=300, ge=1, le=5000)
    page_image_long_side: int = Field(default=1800, ge=800, le=4000)
    poppler_path: str | None = None
    model_server_allowed_suffixes: list[str] = Field(default_factory=lambda: ["trycloudflare.com"])
    logfire_token: SecretStr | None = None
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "lexisgraph"
    langsmith_endpoint: str | None = None
    langsmith_hide_inputs: bool = True
    langsmith_hide_outputs: bool = True
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_base_url: str = "https://cloud.langfuse.com"
    encode_retries: int = Field(default=3, ge=0, le=10)
    encode_retry_delay_seconds: float = Field(default=2.0, ge=0, le=60)
    page_read_max_tokens: int = Field(default=3000, ge=256, le=5000)
    page_read_json_schema: bool = True
    embed_query_instruction: str = Field(
    default="Given a question about a legal document, retrieve the page text that answers it",
    min_length=5,
    max_length=300,
)
    bm25_language: str = "english"
    bm25_avg_len: float = Field(default=256.0, gt=0, le=100000)
    bm25_model_dir: Path | None = None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
