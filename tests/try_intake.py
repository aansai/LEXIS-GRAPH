from pathlib import Path

from lexisgraph.graph.client import close_neo4j_driver
from lexisgraph.ingestion.intake import run_intake
from lexisgraph.ingestion.registry import get_document_summary, list_documents

data = Path("tests/data/flash_atten_sample.pdf").read_bytes()
result = run_intake("tenant_a", "sample_contract.pdf", data)
print(result.document_id, result.page_count)
print(get_document_summary(result.document_id, "tenant_a")["pages"][0])
print([d["filename"] for d in list_documents("tenant_a")])
close_neo4j_driver()