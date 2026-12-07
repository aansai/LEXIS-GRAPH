import re
from datetime import UTC, datetime
from typing import Any

import logfire

from lexisgraph.core.config import Settings, get_settings
from lexisgraph.core.schemas import (
    Document,
    DocumentStatus,
    Page,
    PageStatus,
    StepName,
    StepStatus,
)
from lexisgraph.graph.client import run_cypher


ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
MAX_ERROR_CHARS = 500
STEP_PROPERTY = {step: f"{step.value}_status" for step in StepName}
STEP_ERROR_PROPERTY = {step: f"{step.value}_error" for step in StepName}

# One Cypher list with the status of every step.
# A missing status counts as "pending". These names come from our own
# enums, never from user input, so it is safe to put them in the query text.
ALL_STEPS_CYPHER = ", ".join(
    f"coalesce(p.{STEP_PROPERTY[step]}, '{StepStatus.PENDING.value}')"
    for step in StepName
)


class RecordNotFoundError(LookupError):
    """The document or page was not found."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _page_id(document_id: str, page_number: int) -> str:
    return f"{document_id}:{page_number}"


def _check_id(value: Any, name: str) -> str:
    if not isinstance(value, str) or not ID_PATTERN.fullmatch(value):
        raise ValueError(f"Invalid {name}: {value}")
    return value


def _check_page_number(value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"Invalid page_number: {value}")
    return value


def _clean_error(error: Any, *, required: bool, what: str) -> str | None:
    text = "" if error is None else str(error).strip()
    if required and not text:
        raise ValueError(f"Give a reason when {what} failed")
    return text[:MAX_ERROR_CHARS] or None


def _document_row(node: dict) -> dict:
    return {
        "document_id": node["document_id"],
        "filename": node["filename"],
        "status": node["status"],
        "page_count": node.get("page_count"),
        "error": node.get("error"),
        "created_at": node["created_at"],
        "updated_at": node["updated_at"],
    }


def _step_view(node: dict) -> dict:
    results = {}
    for step in StepName:
        results[step.value] = {
            "status": node.get(STEP_PROPERTY[step], StepStatus.PENDING.value),
            "error": node.get(STEP_ERROR_PROPERTY[step]),
        }
    return results


def create_document_record(
    document_id: str,
    tenant_id: str,
    filename: str,
    file_path: str,
    *,
    settings: Settings | None = None,
) -> Document:
    settings = settings or get_settings()
    document_id = _check_id(document_id, "document_id")
    tenant_id = _check_id(tenant_id, "tenant_id")

    document = Document(
        document_id=document_id,
        tenant_id=tenant_id,
        filename=filename,
        file_path=str(file_path),
    )

    rows = run_cypher(
        """
        MERGE (d:Document {document_id: $document_id})
        ON CREATE SET d.tenant_id = $tenant_id,
                      d.filename = $filename,
                      d.file_path = $file_path,
                      d.status = $status,
                      d.created_at = $now,
                      d.updated_at = $now
        RETURN d.tenant_id AS tenant_id
        """,
        {
            "document_id": document.document_id,
            "tenant_id": document.tenant_id,
            "filename": document.filename,
            "file_path": document.file_path,
            "status": document.status.value,
            "now": document.created_at.isoformat(),
        },
        write=True,
        settings=settings,
    )

    if not rows or rows[0]["tenant_id"] != tenant_id:
        raise ValueError("This document id is already used")

    logfire.info(
        "Document record created",
        document_id=document_id,
        tenant_id=tenant_id,
    )
    return document


def create_page_records(
    pages: list[Page],
    *,
    settings: Settings | None = None,
) -> int:
    settings = settings or get_settings()

    if not pages:
        raise ValueError("There are no pages to save")

    document_ids = {page.document_id for page in pages}
    tenant_ids = {page.tenant_id for page in pages}
    if len(document_ids) != 1 or len(tenant_ids) != 1:
        raise ValueError("All pages must belong to one document and one tenant")

    document_id = _check_id(next(iter(document_ids)), "document_id")
    tenant_id = _check_id(next(iter(tenant_ids)), "tenant_id")

    page_numbers = [page.page_number for page in pages]
    if len(page_numbers) != len(set(page_numbers)):
        raise ValueError("Two pages have the same page number")

    page_rows = [
        {
            "page_id": _page_id(document_id, page.page_number),
            "page_number": page.page_number,
            "image_path": str(page.image_path),
        }
        for page in sorted(pages, key=lambda p: p.page_number)
    ]
    step_defaults = {
        STEP_PROPERTY[step]: StepStatus.PENDING.value for step in StepName
    }

    rows = run_cypher(
        """
        MATCH (d:Document {document_id: $document_id, tenant_id: $tenant_id})
        SET d.page_count = $page_count, d.updated_at = $now
        WITH d
        UNWIND $pages AS row
        MERGE (p:Page {page_id: row.page_id})
        ON CREATE SET p += $step_defaults,
                      p.document_id = d.document_id,
                      p.tenant_id = d.tenant_id,
                      p.page_number = row.page_number,
                      p.image_path = row.image_path,
                      p.status = $page_status,
                      p.created_at = $now,
                      p.updated_at = $now
        MERGE (d)-[:HAS_PAGE]->(p)
        RETURN count(p) AS saved
        """,
        {
            "document_id": document_id,
            "tenant_id": tenant_id,
            "page_count": len(pages),
            "now": _now(),
            "page_status": PageStatus.NEW.value,
            "step_defaults": step_defaults,
            "pages": page_rows,
        },
        write=True,
        settings=settings,
    )

    saved = rows[0]["saved"] if rows else 0
    if saved == 0:
        raise RecordNotFoundError(
            "The document was not found. Create the document record first."
        )

    logfire.info(
        "Page records created",
        document_id=document_id,
        tenant_id=tenant_id,
        pages=saved,
    )
    return saved


def set_page_step_status(
    document_id: str,
    tenant_id: str,
    page_number: int,
    step: StepName | str,
    status: StepStatus | str,
    error: Any = None,
    *,
    settings: Settings | None = None,
) -> PageStatus:
    settings = settings or get_settings()
    document_id = _check_id(document_id, "document_id")
    tenant_id = _check_id(tenant_id, "tenant_id")
    page_number = _check_page_number(page_number)
    step = StepName(step)
    status = StepStatus(status)
    reason = _clean_error(
        error,
        required=status is StepStatus.FAILED,
        what=f"the {step.value} step",
    )

    # Property names and status words come from our own enums, never from user input.
    cypher = f"""
    MATCH (p:Page {{page_id: $page_id, tenant_id: $tenant_id}})
    SET p.{STEP_PROPERTY[step]} = $status,
        p.{STEP_ERROR_PROPERTY[step]} = $reason,
        p.updated_at = $now
    WITH p
    SET p.status = CASE
        WHEN '{StepStatus.FAILED.value}' IN [{ALL_STEPS_CYPHER}]
            THEN '{PageStatus.FAILED.value}'
        WHEN all(s IN [{ALL_STEPS_CYPHER}] WHERE s = '{StepStatus.DONE.value}')
            THEN '{PageStatus.INDEXED.value}'
        WHEN '{StepStatus.DONE.value}' IN [{ALL_STEPS_CYPHER}]
            THEN '{PageStatus.INDEXING.value}'
        ELSE '{PageStatus.NEW.value}'
    END
    RETURN p.status AS status
    """

    rows = run_cypher(
        cypher,
        {
            "page_id": _page_id(document_id, page_number),
            "tenant_id": tenant_id,
            "status": status.value,
            "reason": reason,
            "now": _now(),
        },
        write=True,
        settings=settings,
    )
    if not rows:
        raise RecordNotFoundError(
            f"Page {page_number} of this document was not found"
        )

    new_status = PageStatus(rows[0]["status"])
    logfire.info(
        "Page step status updated",
        document_id=document_id,
        tenant_id=tenant_id,
        page_number=page_number,
        step=step.value,
        step_status=status.value,
        page_status=new_status.value,
    )
    return new_status


def set_document_status(
    document_id: str,
    tenant_id: str,
    status: DocumentStatus | str,
    error: Any = None,
    *,
    settings: Settings | None = None,
) -> None:
    settings = settings or get_settings()
    document_id = _check_id(document_id, "document_id")
    tenant_id = _check_id(tenant_id, "tenant_id")
    status = DocumentStatus(status)
    reason = _clean_error(
        error,
        required=status is DocumentStatus.FAILED,
        what="the document",
    )

    rows = run_cypher(
        """
        MATCH (d:Document {document_id: $document_id, tenant_id: $tenant_id})
        SET d.status = $status, d.error = $reason, d.updated_at = $now
        RETURN d.document_id AS document_id
        """,
        {
            "document_id": document_id,
            "tenant_id": tenant_id,
            "status": status.value,
            "reason": reason,
            "now": _now(),
        },
        write=True,
        settings=settings,
    )
    if not rows:
        raise RecordNotFoundError("The document was not found")

    logfire.info(
        "Document status updated",
        document_id=document_id,
        tenant_id=tenant_id,
        status=status.value,
    )


def get_document_summary(
    document_id: str,
    tenant_id: str,
    *,
    settings: Settings | None = None,
) -> dict:
    document_id = _check_id(document_id, "document_id")
    tenant_id = _check_id(tenant_id, "tenant_id")
    settings = settings or get_settings()

    rows = run_cypher(
        """
        MATCH (d:Document {document_id: $document_id, tenant_id: $tenant_id})
        OPTIONAL MATCH (d)-[:HAS_PAGE]->(p:Page)
        RETURN d AS document, collect(p) AS pages
        """,
        {"document_id": document_id, "tenant_id": tenant_id},
        write=False,
        settings=settings,
    )
    if not rows:
        raise RecordNotFoundError("The document was not found")

    result = _document_row(rows[0]["document"])
    pages = sorted(rows[0]["pages"], key=lambda page: page["page_number"])
    result["pages"] = [
        {
            "page_number": page["page_number"],
            "image_path": page.get("image_path"),
            "status": page["status"],
            "steps": _step_view(page),
        }
        for page in pages
    ]
    return result


def list_documents(
    tenant_id: str,
    *,
    limit: int = 100,
    settings: Settings | None = None,
) -> list[dict]:
    tenant_id = _check_id(tenant_id, "tenant_id")
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 1000:
        raise ValueError("limit must be between 1 and 1000")
    settings = settings or get_settings()

    rows = run_cypher(
        """
        MATCH (d:Document {tenant_id: $tenant_id})
        RETURN d AS document
        ORDER BY d.created_at DESC
        LIMIT $limit
        """,
        {"tenant_id": tenant_id, "limit": limit},
        write=False,
        settings=settings,
    )
    return [_document_row(row["document"]) for row in rows]


def get_unfinished_pages(
    document_id: str,
    tenant_id: str,
    *,
    settings: Settings | None = None,
) -> list[dict]:
    document_id = _check_id(document_id, "document_id")
    tenant_id = _check_id(tenant_id, "tenant_id")
    settings = settings or get_settings()

    cypher = f"""
    MATCH (d:Document {{document_id: $document_id, tenant_id: $tenant_id}})
    OPTIONAL MATCH (d)-[:HAS_PAGE]->(p:Page)
    WHERE any(s IN [{ALL_STEPS_CYPHER}] WHERE s <> '{StepStatus.DONE.value}')
    RETURN p AS page
    ORDER BY p.page_number
    """
    rows = run_cypher(
        cypher,
        {"document_id": document_id, "tenant_id": tenant_id},
        write=False,
        settings=settings,
    )
    if not rows:
        raise RecordNotFoundError("The document was not found")

    result = []
    for row in rows:
        page = row["page"]
        if page is None:
            continue  # the document exists but has no unfinished pages
        steps = _step_view(page)
        todo = [
            step.value
            for step in StepName
            if steps[step.value]["status"] != StepStatus.DONE.value
        ]
        failed = {
            step.value: steps[step.value]["error"]
            for step in StepName
            if steps[step.value]["status"] == StepStatus.FAILED.value
        }
        result.append(
            {
                "page_number": page["page_number"],
                "image_path": page.get("image_path"),
                "todo": todo,
                "failed": failed,
            }
        )
    return result