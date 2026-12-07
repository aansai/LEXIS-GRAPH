import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from uuid import uuid4

import logfire
from langsmith import traceable

from lexisgraph.core.config import Settings, get_settings
from lexisgraph.core.schemas import DocumentStatus, Page
from lexisgraph.core.storage import save_file
from lexisgraph.ingestion.page_images import render_pdf_pages, save_page_images
from lexisgraph.ingestion.registry import (
    ID_PATTERN,
    create_document_record,
    create_page_records,
    set_document_status,
)

PDF_MARK = b"%PDF-"


class InvalidPdfError(ValueError):
    """The uploaded file is not an acceptable PDF."""


@dataclass(frozen=True)
class IntakeResult:
    document_id: str
    tenant_id: str
    pdf_path: str
    page_count: int
    image_paths: list[str]


def check_pdf(filename: str, data: bytes, *, settings: Settings | None = None) -> None:
    """Check the name, the size and the first bytes. Raise InvalidPdfError if bad."""
    settings = settings or get_settings()

    if not isinstance(filename, str) or not filename.lower().endswith(".pdf"):
        raise InvalidPdfError(
            "Only PDF files are accepted. The file name must end with .pdf"
        )

    if not data:
        raise InvalidPdfError("The file is empty")

    limit_bytes = settings.max_pdf_mb * 1024 * 1024
    if len(data) > limit_bytes:
        size_mb = len(data) / 1024 / 1024
        raise InvalidPdfError(
            f"The PDF is {size_mb:.1f} MB. The limit is {settings.max_pdf_mb} MB."
        )

    if PDF_MARK not in data[:1024]:
        raise InvalidPdfError(
            "This file is not a real PDF. A PDF must start with %PDF-"
        )


def save_original_pdf(
    tenant_id: str,
    filename: str,
    data: bytes,
    *,
    settings: Settings | None = None,
) -> tuple[str, str]:
    """Save the original PDF under a new random id. Return (document_id, path)."""
    settings = settings or get_settings()

    # The tenant id becomes a folder name, so it must be safe.
    if not isinstance(tenant_id, str) or not ID_PATTERN.fullmatch(tenant_id):
        raise ValueError("tenant_id may only have letters, digits, - and _")

    # A bad file is never saved, even if the caller forgot to check it.
    check_pdf(filename, data, settings=settings)

    document_id = uuid4().hex
    # The name the user typed is never used as a path.
    relative_path = f"tenants/{tenant_id}/{document_id}/original.pdf"
    save_file(relative_path, data, root=settings.storage_root)

    # Do not log the file name. It can hold a client's name.
    logfire.info(
        "original pdf saved",
        document_id=document_id,
        tenant_id=tenant_id,
        n_bytes=len(data),
    )
    return document_id, relative_path


def _display_name(filename: str) -> str:
    """A safe name for display only. It is never used as a path."""
    name = PurePosixPath(str(filename).replace("\\", "/")).name
    name = "".join(char for char in name if char.isprintable())
    name = name[:255].strip()
    return name or "document.pdf"


@traceable(
    name="intake_run",
    run_type="chain",
    process_inputs=lambda inputs: {
        "tenant_id": inputs.get("tenant_id"),
        "n_bytes": len(inputs.get("data") or b""),
    },
)
def run_intake(
    tenant_id: str,
    filename: str,
    data: bytes,
    *,
    settings: Settings | None = None,
) -> IntakeResult:
    """Check and save the PDF, draw its pages, and record everything."""
    settings = settings or get_settings()
    start = time.perf_counter()

    # A bad file raises here, and nothing is recorded anywhere.
    document_id, pdf_path = save_original_pdf(
        tenant_id, filename, data, settings=settings
    )
    create_document_record(
        document_id,
        tenant_id,
        _display_name(filename),
        pdf_path,
        settings=settings,
    )

    try:
        pages = render_pdf_pages(
            Path(settings.storage_root) / pdf_path, settings=settings
        )
        image_paths = save_page_images(
            pages, tenant_id, document_id, settings=settings
        )
        page_records = [
            Page(
                document_id=document_id,
                tenant_id=tenant_id,
                page_number=number,
                image_path=path,
            )
            for number, path in enumerate(image_paths, start=1)
        ]
        create_page_records(page_records, settings=settings)
    except Exception as error:
        try:
            set_document_status(
                document_id,
                tenant_id,
                DocumentStatus.FAILED,
                f"intake failed: {error}",
                settings=settings,
            )
        except Exception:
            # Even if saving the failed status breaks, the caller must see the real error.
            logfire.exception(
                "could not save the failed status",
                document_id=document_id,
                tenant_id=tenant_id,
            )
        logfire.error(
            "document intake failed",
            document_id=document_id,
            tenant_id=tenant_id,
            error=str(error),
        )
        raise

    logfire.info(
        "document intake finished",
        document_id=document_id,
        tenant_id=tenant_id,
        page_count=len(image_paths),
        seconds=round(time.perf_counter() - start, 3),
    )
    return IntakeResult(
        document_id, tenant_id, pdf_path, len(image_paths), image_paths
    )