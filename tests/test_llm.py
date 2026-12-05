import io

import pytest
from PIL import Image

from lexisgraph.core.llm import image_to_data_url, post_to_server


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (50, 50), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def test_image_to_data_url():
    assert image_to_data_url(_png_bytes()).startswith("data:image/png;base64,")


def test_empty_image_is_blocked():
    with pytest.raises(ValueError):
        image_to_data_url(b"")


def test_bad_path_is_blocked():
    with pytest.raises(ValueError):
        post_to_server("retriever", "../etc", {})