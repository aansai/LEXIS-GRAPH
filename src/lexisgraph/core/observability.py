import os

import logfire
from langsmith import utils as langsmith_utils

from lexisgraph.core.config import Settings

_logfire_ready = False


def setup_logfire(settings: Settings) -> None:
    global _logfire_ready
    if _logfire_ready:
        return

    logfire.configure(
        service_name="lexisgraph",
        environment=settings.environment,
        token=settings.logfire_token.get_secret_value() if settings.logfire_token else None,
    )
    _logfire_ready = True  # set only after configure works
    logfire.info("Logfire configured")


def setup_langsmith(settings: Settings) -> None:
    if settings.langsmith_tracing and settings.langsmith_api_key is None:
        raise ValueError("LangSmith API key is required for tracing")

    os.environ["LANGSMITH_TRACING"] = "true" if settings.langsmith_tracing else "false"

    if settings.langsmith_tracing:
        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key.get_secret_value()
        os.environ["LANGSMITH_HIDE_INPUTS"] = str(settings.langsmith_hide_inputs).lower()
        if settings.langsmith_project:
            os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
        if settings.langsmith_endpoint:
            os.environ["LANGSMITH_ENDPOINT"] = str(settings.langsmith_endpoint)

    # clear the caches AFTER setting the env vars, so LangSmith reads the new values
    langsmith_utils.get_env_var.cache_clear()
    langsmith_utils.get_tracer_project.cache_clear()

    logfire.info("LangSmith configured")