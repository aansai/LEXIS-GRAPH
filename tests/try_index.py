from pathlib import Path

from qdrant_client import models

from lexisgraph.core.model_registry import set_server_address
from lexisgraph.graph.client import close_neo4j_driver
from lexisgraph.indexing.qdrant_store import (
    create_collection, create_payload_indexes, get_qdrant_client, save_visual_vectors,
)
from lexisgraph.indexing.visual_encoder import encode_page_image, encode_query_text
from lexisgraph.ingestion.registry import get_document_summary

# Connect to the Colab server (paste the NEW url every time Colab restarts)
set_server_address("retriever", "https://lined-automatic-purchases-bargains.trycloudflare.com")

DATA_ROOT = Path("data")  # the folder that holds tenants/...
MAX_PAGES = 4
tenant = "tenant_a"
doc = "37f611127ef84148adecd00c5204ac5e"  # document_id printed by try_intake.py

# 1. One-time setup (safe to run again)
print(create_collection())
create_payload_indexes()

# 2. Take the pages that intake already saved, encode them, and save the vectors
summary = get_document_summary(doc, tenant)
pages = summary["pages"][:MAX_PAGES]

for page in pages:
    i = page["page_number"]
    png = (DATA_ROOT / page["image_path"]).read_bytes()

    vectors = encode_page_image(png, document_id=doc, page_number=i)
    print(f"page {i}: vectors {vectors.shape} = {round(vectors.nbytes / 1e6, 2)} MB")
    save_visual_vectors(tenant, doc, i, vectors, image_path=page["image_path"])

# 3. Ask a question
query = encode_query_text("How does FlashAttention reduce memory reads and writes?")
hits = get_qdrant_client().query_points(
    collection_name="lexisgraph_pages",
    query=query.tolist(),
    using="visual",
    limit=3,
    query_filter=models.Filter(must=[
        models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant)),
        models.FieldCondition(key="document_id", match=models.MatchValue(value=doc)),
    ]),
).points
for hit in hits:
    print(hit.score, hit.payload["document_id"], hit.payload["page_number"])

close_neo4j_driver()