import copy
import json
import re
import time

import logfire
from langsmith import traceable
from PIL import Image
from pydantic import ValidationError

from lexisgraph.core.config import Settings, get_settings
from lexisgraph.core.llm import call_vlm
from lexisgraph.core.prompts import fetch_prompt, render_prompt
from lexisgraph.core.schemas import PageUnderstanding


PAGE_PROMPT_NAME = "page_reader"
MAX_ATTEMPTS = 2            # the first try plus one retry
RETRY_TEMPERATURE = 0.2     # the retry is a little random, so it is not the same answer again
MAX_ANSWER_CHARS = 200_000  # an answer longer than this is not a page
MAX_PAGE_TYPE_CHARS = 40


class PageParseError(ValueError):
    def __init__(self, message: str, *, cut_off: bool = False) -> None:
        super().__init__(message)
        self.cut_off = cut_off


def _response_format() -> dict:
    schema = copy.deepcopy(PageUnderstanding.model_json_schema())
    schema.pop("title", None)
    schema["required"] = list(schema["properties"])
    schema["additionalProperties"] = False
    for field in schema["properties"].values():
        field.pop("title", None)
        field.pop("default", None)
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "page_understanding",
            "schema": schema,
            "strict": True,
        },
    }


def _clean_page_type(value: str) -> str:
    text = value.lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    text = text[:MAX_PAGE_TYPE_CHARS].strip("_")
    if not text:
        return "other"
    return text


def parse_page_result(answer: str) -> PageUnderstanding:
    if not isinstance(answer, str) or not answer.strip():
        raise PageParseError("The model answer is empty")

    if len(answer) > MAX_ANSWER_CHARS:
        raise PageParseError("The model answer is too long")

    text = answer.strip()

    start = text.find("{")
    if start == -1:
        raise PageParseError("The model answer has no JSON object in it")

    rest = text[start:]
    try:
        data, _ = json.JSONDecoder().raw_decode(rest)
    except json.JSONDecodeError as error:
        cut_off = (
            error.msg.startswith("Unterminated string")
            or error.pos >= len(rest) - 1
        )
        if cut_off:
            raise PageParseError("The model answer was cut off", cut_off=True) from error
        raise PageParseError("The model answer is not valid JSON") from error

    if not isinstance(data, dict):
        raise PageParseError("The model answer is not a JSON object")

    data = dict(data)
    if data.get("tables") is None:
        data["tables"] = []
    chart_summary = data.get("chart_summary")
    if isinstance(chart_summary, str) and not chart_summary.strip():
        data["chart_summary"] = None
    if isinstance(data.get("page_type"), str):
        data["page_type"] = data["page_type"].strip()

    try:
        page = PageUnderstanding.model_validate(data)
    except ValidationError as error:
        fields = sorted({
            ".".join(str(part) for part in item["loc"])
            for item in error.errors(include_input=False)
        })
        raise PageParseError(
            f"The model answer does not match the page shape. Problem fields: {', '.join(fields)}"
        ) from error

    return PageUnderstanding(
        text=page.text.strip(),
        tables=[table.strip() for table in page.tables if table.strip()],
        chart_summary=page.chart_summary.strip() if page.chart_summary else None,
        has_signature=page.has_signature,
        page_type=_clean_page_type(page.page_type),
    )


@traceable(
    name="read_page",
    run_type="chain",
    process_inputs=lambda inputs: {
        "document_id": inputs.get("document_id"),
        "page_number": inputs.get("page_number"),
    },
    process_outputs=lambda outputs: {
        "page_type": getattr(outputs, "page_type", None),
        "text_chars": len(getattr(outputs, "text", "") or ""),
        "n_tables": len(getattr(outputs, "tables", []) or []),
    },
)
def read_page(
    image: bytes | Image.Image,
    *,
    document_id: str | None = None,
    page_number: int | None = None,
    settings: Settings | None = None,
) -> PageUnderstanding:
    settings = settings or get_settings()
    prompt = fetch_prompt(PAGE_PROMPT_NAME)
    prompt_text = render_prompt(prompt)

    response_format = _response_format() if settings.page_read_json_schema else None

    started = time.perf_counter()
    with logfire.span(
        "read page",
        document_id=document_id,
        page_number=page_number,
        prompt_version=prompt.version,
    ) as span:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            answer = call_vlm(
                prompt_text,
                [image],
                max_tokens=settings.page_read_max_tokens,
                temperature=0.0 if attempt == 1 else RETRY_TEMPERATURE,
                response_format=response_format,
                settings=settings,
            )
            try:
                page = parse_page_result(answer)
                break
            except PageParseError as error:
                span.set_attribute("last_problem", str(error))
                if error.cut_off:
                    raise PageParseError(
                        "The page answer was cut off. Raise PAGE_READ_MAX_TOKENS (the limit is 5000).",
                        cut_off=True,
                    ) from error
                if attempt == MAX_ATTEMPTS:
                    raise PageParseError(
                        f"The page answer was still broken after {MAX_ATTEMPTS} tries: {error}"
                    ) from error
                logfire.warn(
                    "page answer was broken, trying once more",
                    attempt=attempt,
                    problem=str(error),
                )

        span.set_attribute("seconds", round(time.perf_counter() - started, 3))
        span.set_attribute("attempts", attempt)
        span.set_attribute("page_type", page.page_type)
        span.set_attribute("text_chars", len(page.text))
        span.set_attribute("n_tables", len(page.tables))
        span.set_attribute("has_signature", page.has_signature)

    return page