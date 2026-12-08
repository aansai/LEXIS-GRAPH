from pathlib import Path

from qdrant_client import models

from lexisgraph.indexing.qdrant_store import (
    create_collection, create_payload_indexes, get_qdrant_client, save_visual_vectors,
)
from lexisgraph.indexing.visual_encoder import encode_page_image, encode_query_text

# 1. One-time setup (safe to run again)
print(create_collection())          # True the first time, False later
create_payload_indexes()

# 2. Encode and save one real page (use your own ids and path)
tenant, doc = "tenant_a", "<your document id from Module 3>"
png = Path("<storage root>/tenants/tenant_a/<id>/pages/page_0001.png").read_bytes()
vectors = encode_page_image(png, document_id=doc, page_number=1)
print("page vectors:", vectors.shape, "=", round(vectors.nbytes / 1e6, 2), "MB")
save_visual_vectors(tenant, doc, 1, vectors, image_path="tenants/tenant_a/.../page_0001.png")

# 3. Ask a question
query = encode_query_text("What is the penalty for late payment?")
hits = get_qdrant_client().query_points(
    collection_name="lexisgraph_pages",
    query=query.tolist(),
    using="visual",
    limit=3,
    query_filter=models.Filter(must=[
        models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant))
    ]),
).points
for hit in hits:
    print(hit.score, hit.payload["document_id"], hit.payload["page_number"])

