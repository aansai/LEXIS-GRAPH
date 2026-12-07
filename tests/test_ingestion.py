from pathlib import Path

import pytest
from pdf2image import pdfinfo_from_path

from lexisgraph.core.schemas import Page, PageStatus
from lexisgraph.ingestion.intake import InvalidPdfError, check_pdf
from lexisgraph.ingestion.page_images import render_pdf_pages
from lexisgraph.ingestion.registry import (
    create_document_record,
    create_page_records,
    get_unfinished_pages,
    set_page_step_status,
)

SAMPLE_PDF = Path(__file__).parent / "data" / "flash_atten_sample.pdf"


def test_check_pdf_rejects_wrong_file_type(test_settings):
    # Case A: the content looks like a PDF, but the name is wrong.
    with pytest.raises(InvalidPdfError, match="Only PDF"):
        check_pdf("notes.txt", b"%PDF-1.4 fake", settings=test_settings)

    # Case B: the name is right, but the content is not a PDF.
    with pytest.raises(InvalidPdfError, match="not a real PDF"):
        check_pdf("fake.pdf", b"this is not a pdf at all", settings=test_settings)


def test_render_pdf_pages_matches_page_count(test_settings):
    if not SAMPLE_PDF.is_file():
        pytest.skip(f"Sample PDF is missing: {SAMPLE_PDF}")

    # Count the pages in a different way than the code under test.
    expected = int(
        pdfinfo_from_path(
            str(SAMPLE_PDF),
            poppler_path=test_settings.poppler_path,
        )["Pages"]
    )

    images = list(render_pdf_pages(SAMPLE_PDF, settings=test_settings))
    try:
        assert len(images) == expected
        assert [number for number, _ in images] == list(range(1, expected + 1))
    finally:
        for _, image in images:
            image.close()


def test_get_unfinished_pages_after_one_step_done(neo4j_settings):
    document_id = "doc_test_unfinished"
    tenant_id = "test_tenant"  # the test_ start lets the fixture clean up

    create_document_record(
        document_id,
        tenant_id,
        "sample_contract.pdf",
        f"tenants/{tenant_id}/{document_id}/original.pdf",
        settings=neo4j_settings,
    )
    create_page_records(
        [
            Page(
                document_id=document_id,
                tenant_id=tenant_id,
                page_number=number,
                image_path=f"page_{number}.png",
            )
            for number in (1, 2)
        ],
        settings=neo4j_settings,
    )

    # Finish one step on page 1. Some work is done, but not all.
    new_status = set_page_step_status(
        document_id, tenant_id, 1, "visual", "done", settings=neo4j_settings
    )
    assert new_status == PageStatus.INDEXING

    unfinished = get_unfinished_pages(document_id, tenant_id, settings=neo4j_settings)

    # Main point: page 1 has one step done, and it is still listed.
    assert [page["page_number"] for page in unfinished] == [1, 2]

    by_number = {page["page_number"]: page for page in unfinished}
    assert by_number[1]["todo"] == ["reading", "text", "graph"]
    assert by_number[2]["todo"] == ["visual", "reading", "text", "graph"]