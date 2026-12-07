import time
from dataclasses import dataclass
from pathlib import PurePosixPath
from uuid import uuid4

import logfire
from langsmith import traceable

from lexisgraph.core.config import Settings, get_settings
from lexisgraph.core.schemas import DocumentStatus, Page
from lexisgraph.core.storage import save_file
from lexisgraph.ingestion.page_images import render_pdf_pages, save_page_images
from lexisgraph.ingestion.registry import (
    ID_PATTERN, create_document_record, create_page_records, set_document_status,
)

PDF_MARK = b"%PDF-"


class InvalidPdfError(ValueError):
    pass


@dataclass(frozen=True)
class IntakeResult:
    document_id: str
    tenant_id: str
    pdf_path: str
    page_count: int
    image_paths: list[str]