import io
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

import logfire
from pdf2image import convert_from_path, pdfinfo_from_path
from pdf2image.exceptions import (
    PDFInfoNotInstalledError,
    PDFPageCountError,
    PDFPopplerTimeoutError,
    PDFSyntaxError,
)
from PIL import Image

from lexisgraph.core.config import Settings, get_settings
from lexisgraph.core.storage import save_file

BATCH_SIZE = 10
INFO_TIMEOUT_SECONDS = 60
RENDER_TIMEOUT_SECONDS = 120
SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")

POPPLER_MISSING_MESSAGE = (
    "Poppler is not installed. Install poppler-utils (Linux) "
    "or set POPPLER_PATH (Windows)."
)


class PdfRenderError(RuntimeError):
    """The PDF could not be opened or drawn."""

def _render_in_batches(
    path: Path,
    page_count: int,
    settings: Settings,
) -> Iterator[tuple[int, Image.Image]]:
    for first in range(1, page_count + 1, BATCH_SIZE):
        last = min(first + BATCH_SIZE - 1, page_count)

        try:
            images = convert_from_path(
                str(path),
                first_page=first,
                last_page=last,
                size=settings.page_image_long_side,
                poppler_path=settings.poppler_path,
                timeout=RENDER_TIMEOUT_SECONDS,
            )
        except PDFInfoNotInstalledError as exc:
            raise PdfRenderError(POPPLER_MISSING_MESSAGE) from exc
        except PDFPopplerTimeoutError as exc:
            raise PdfRenderError(
                f"Pages {first} to {last} took too long to draw"
            ) from exc
        except (PDFSyntaxError, PDFPageCountError) as exc:
            raise PdfRenderError(
                f"Pages {first} to {last} could not be read"
            ) from exc

        # Poppler can skip a broken page without telling us. Counting catches it.
        if len(images) != last - first + 1:
            for image in images:
                image.close()
            raise PdfRenderError(
                f"Pages {first} to {last} could not all be drawn"
            )

        for offset, image in enumerate(images):
            yield first + offset, image


def render_pdf_pages(
    pdf_path: str | Path,
    *,
    settings: Settings | None = None,
) -> Iterator[tuple[int, Image.Image]]:
    settings = settings or get_settings()

    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    try:
        info = pdfinfo_from_path(
            str(path),
            poppler_path=settings.poppler_path,
            timeout=INFO_TIMEOUT_SECONDS,
        )
        page_count = int(info["Pages"])
    except PDFInfoNotInstalledError as exc:
        raise PdfRenderError(POPPLER_MISSING_MESSAGE) from exc
    except PDFPopplerTimeoutError as exc:
        raise PdfRenderError("Reading the PDF took too long") from exc
    except (PDFPageCountError, KeyError, ValueError) as exc:
        # Poppler cannot tell a damaged PDF from a password PDF.
        raise PdfRenderError(
            "The PDF is damaged or protected by a password"
        ) from exc

    if page_count < 1:
        raise PdfRenderError("The PDF has no pages")
    if page_count > settings.max_pdf_pages:
        raise PdfRenderError(
            f"The PDF has {page_count} pages. "
            f"The limit is {settings.max_pdf_pages} pages."
        )

    logfire.info("pdf opened", page_count=page_count)
    return _render_in_batches(path, page_count, settings)




def save_page_images(
    pages: Iterable[tuple[int, Image.Image]],
    tenant_id: str,
    document_id: str,
    *,
    settings: Settings | None = None,
) -> list[str]:
    """Save every page image as a PNG and return the relative paths."""
    settings = settings or get_settings()

    # These two values go into a file path, so they must be safe.
    for name, value in (("tenant_id", tenant_id), ("document_id", document_id)):
        if not isinstance(value, str) or not SAFE_ID.fullmatch(value):
            raise ValueError(f"Invalid {name}: {value}")

    saved: list[str] = []

    for page_number, image in pages:
        relative_path = (
            f"tenants/{tenant_id}/{document_id}/pages/page_{page_number:04d}.png"
        )

        buffer = io.BytesIO()
        rgb = image.convert("RGB")
        rgb.save(buffer, format="PNG")
        rgb.close()
        image.close()

        save_file(relative_path, buffer.getvalue(), root=settings.storage_root)
        saved.append(relative_path)

    logfire.info(
        "page images saved",
        tenant_id=tenant_id,
        document_id=document_id,
        pages=len(saved),
    )
    return saved