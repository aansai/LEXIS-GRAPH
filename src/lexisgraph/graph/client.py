import threading
import time
from typing import Any
from urllib.parse import urlsplit

import logfire
from neo4j import Driver, GraphDatabase, RoutingControl
from neo4j.exceptions import AuthError, ServiceUnavailable, SessionExpired

from lexisgraph.core.config import Settings, get_settings
from lexisgraph.core.observability import setup_logfire


class Neo4jUnavailableError(RuntimeError):
    """Neo4j cannot be reached, or it refused our login."""


SCHEMA_STATEMENTS = (
    "CREATE CONSTRAINT document_id_unique IF NOT EXISTS "
    "FOR (d:Document) REQUIRE d.document_id IS UNIQUE",
    "CREATE CONSTRAINT page_id_unique IF NOT EXISTS "
    "FOR (p:Page) REQUIRE p.page_id IS UNIQUE",
    "CREATE INDEX document_tenant IF NOT EXISTS "
    "FOR (d:Document) ON (d.tenant_id)",
)

_driver: Driver | None = None
_lock = threading.Lock()


def get_neo4j_driver(settings: Settings | None = None) -> Driver:
    global _driver
    with _lock:
        if _driver is not None:
            return _driver
        settings = settings or get_settings()
        host = urlsplit(settings.neo4j_uri).hostname
        driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(
                settings.neo4j_user,
                settings.neo4j_password.get_secret_value(),
            ),
            connection_timeout=10.0,
            connection_acquisition_timeout=15.0,
            max_connection_lifetime=1800.0,
        )
        try:
            driver.verify_connectivity()
            for statement in SCHEMA_STATEMENTS:
                driver.execute_query(statement, database_=settings.neo4j_database)
        except AuthError as exc:
            driver.close()
            raise Neo4jUnavailableError(
                "Neo4j refused the user name or password. "
                "Check NEO4J_USER and NEO4J_PASSWORD in .env."
            ) from exc
        except (ServiceUnavailable, SessionExpired, OSError) as exc:
            driver.close()
            raise Neo4jUnavailableError(
                f"Neo4j is not reachable at {host}. "
                "Is the container running? (docker compose up -d)"
            ) from exc
        except Exception:
            driver.close()
            raise

        _driver = driver
        logfire.info(
            "Neo4j driver ready: host={host} database={database}",
            host=host,
            database=settings.neo4j_database,
        )
        return driver


def run_cypher(
    query: str,
    params: dict[str, Any] | None = None,
    *,
    write: bool = True,
    settings: Settings | None = None,
) -> list[dict]:

    settings = settings or get_settings()
    if not query.strip():
        raise ValueError("The query is empty")

    driver = get_neo4j_driver(settings)
    routing = RoutingControl.WRITE if write else RoutingControl.READ

    setup_logfire(settings)
    start = time.perf_counter()
    with logfire.span("cypher query", write=write) as span:
        try:
            records, _summary, _keys = driver.execute_query(
                query,
                parameters_=params or {},
                routing_=routing,
                database_=settings.neo4j_database,
            )
        except (ServiceUnavailable, SessionExpired) as exc:
            span.set_attribute("failed", True)
            raise Neo4jUnavailableError(
                "Neo4j stopped answering. Check that the container is running."
            ) from exc

        rows = [record.data() for record in records]
        span.set_attribute("rows", len(rows))
        span.set_attribute("seconds", round(time.perf_counter() - start, 4))

    return rows


def close_neo4j_driver() -> None:
    global _driver
    with _lock:
        driver, _driver = _driver, None
        
    if driver is not None:
        driver.close()
        logfire.info("Neo4j driver closed")
        