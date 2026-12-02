import logfire
from langfuse import Langfuse
from langfuse.model import TextPromptClient
from lexisgraph.core.config import get_settings

_client: Langfuse | None = None


def _get_client() -> Langfuse:
    global _client
    if _client is not None:
        return _client

    settings = get_settings()
    if settings.langfuse_public_key is None or settings.langfuse_secret_key is None:
        raise ValueError("Langfuse keys are missing in .env")

    _client = Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key.get_secret_value(),
        base_url=settings.langfuse_base_url,
        tracing_enabled=False,
    )
    return _client


def fetch_prompt(name: str) -> TextPromptClient:
    if not name or not name.strip():
        raise ValueError("Prompt name is empty")

    client = _get_client()
    prompt = client.get_prompt(name.strip(), label="production", type="text")
    logfire.info("prompt fetched", prompt_name=prompt.name, prompt_version=prompt.version)
    return prompt


def render_prompt(prompt: TextPromptClient, /, **values: object) -> str:
    missing = sorted({n for n in prompt.variables if values.get(n) is None})
    if missing:
        raise ValueError(f"Missing values for prompt variables: {missing}")
    return prompt.compile(**values)