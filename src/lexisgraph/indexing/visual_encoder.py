import time
from typing import Any

import logfire
import numpy as np
from PIL import Image

from lexisgraph.core.config import Settings, get_settings
from lexisgraph.core.llm import image_to_data_url, post_to_server
from lexisgraph.core.model_registry import ServerName, ServerOfflineError, ServerRequestError
from lexisgraph.indexing.qdrant_store import VISUAL_SIZE


