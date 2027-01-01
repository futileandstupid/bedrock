"""Confined WAL-mode SQLite + CAS lake ``CorpusGraphPort`` adapter (INV-BDK-GRAPH-003)."""

import contextlib
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Final

from jezz.guards import (
    ContainedPath,
    IdentifierStr,
    InstanceGuard,
    NonNegativeInt,
    ShortText,
    jezz_callable,
)
from pydantic import Field

from bedrock.domain import (
    ArtifactLakePort,
    ArtifactWriteReceipt,
    BoundedCasVersion,
    BoundedGraphQueryLimit,
    BoundedSdkTimeoutSec,
    CasConflictError,
    GraphEdgeRecord,
    GraphTraversalDirection,
    GraphVertexRecord,
    OptionalShortText,
    PositiveCasVersion,
    Sha256HexStr,
    StoredDocumentSubgraph,
    admits_cas_transition,
    clamp_graph_query_limit,
    clamp_timeout_sec,
    compute_sha256_hex,
    is_valid_byte_span,
    next_cas_version,
    serialize_canonical_subgraph,
    validate_overlay_batch_records,
)

_SCHEMA_STMTS: Final[tuple[str, ...]] = (
    """
    CREATE TABLE IF NOT EXISTS graph_subgraphs (
        graph_namespace TEXT NOT NULL,
        doc_sha256 TEXT NOT NULL,
        subgraph_sha256 TEXT NOT NULL,
        PRIMARY KEY (graph_namespace, doc_sha256)
    ) STRICT
    """,
    """
    CREATE TABLE IF NOT EXISTS graph_vertices (
        graph_namespace TEXT NOT NULL,
        node_id TEXT NOT NULL,
        doc_sha256 TEXT,
        node_kind TEXT NOT NULL,
        node_subtype TEXT NOT NULL,
        canonical_label TEXT NOT NULL,
        vertex_json TEXT NOT NULL,
        PRIMARY KEY (graph_namespace, node_id)
    ) STRICT
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_graph_vertices_kind
    ON graph_vertices (graph_namespace, node_kind, node_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_graph_vertices_kind_sub
    ON graph_vertices (graph_namespace, node_kind, node_subtype, node_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS graph_vertex_external_keys (
        graph_namespace TEXT NOT NULL,
        external_key TEXT NOT NULL,
        node_id TEXT NOT NULL,
        PRIMARY KEY (graph_namespace, external_key, node_id)
    ) STRICT
    """,
    """
    CREATE TABLE IF NOT EXISTS graph_edges (
        graph_namespace TEXT NOT NULL,
        edge_id TEXT NOT NULL,
        source_id TEXT NOT NULL,
        target_id TEXT NOT NULL,
        edge_kind TEXT NOT NULL,
        edge_role TEXT NOT NULL,
        doc_sha256 TEXT,
        edge_json TEXT NOT NULL,
        PRIMARY KEY (graph_namespace, edge_id)
    ) STRICT
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_graph_edges_out_all
    ON graph_edges (graph_namespace, source_id, edge_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_graph_edges_out_kind
    ON graph_edges (graph_namespace, source_id, edge_kind, edge_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_graph_edges_in_all
    ON graph_edges (graph_namespace, target_id, edge_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_graph_edges_in_kind
    ON graph_edges (graph_namespace, target_id, edge_kind, edge_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS graph_overlay_meta (
        graph_namespace TEXT NOT NULL PRIMARY KEY,
        version INTEGER NOT NULL,
        updated_at_epoch_ms INTEGER NOT NULL
    ) STRICT
    """,
)

_SELECT_SUBGRAPH_SHA_SQL: Final[str] = """
SELECT subgraph_sha256 FROM graph_subgraphs WHERE graph_namespace = ? AND doc_sha256 = ?
"""
_INSERT_SUBGRAPH_SQL: Final[str] = """
INSERT INTO graph_subgraphs (graph_namespace, doc_sha256, subgraph_sha256) VALUES (?, ?, ?)
"""
_SELECT_VERTEX_SQL: Final[str] = """
SELECT vertex_json, doc_sha256 FROM graph_vertices WHERE graph_namespace = ? AND node_id = ?
"""
_SELECT_EDGE_DOC_SQL: Final[str] = """
SELECT doc_sha256 FROM graph_edges WHERE graph_namespace = ? AND edge_id = ?
"""
_UPSERT_VERTEX_SQL: Final[str] = """
INSERT OR REPLACE INTO graph_vertices (
    graph_namespace, node_id, doc_sha256, node_kind, node_subtype, canonical_label, vertex_json
) VALUES (?, ?, ?, ?, ?, ?, ?)
"""
_DELETE_VERTEX_XKEYS_SQL: Final[str] = """
DELETE FROM graph_vertex_external_keys WHERE graph_namespace = ? AND node_id = ?
"""
_INSERT_VERTEX_XKEY_SQL: Final[str] = """
INSERT OR REPLACE INTO graph_vertex_external_keys (
    graph_namespace, external_key, node_id
) VALUES (?, ?, ?)
"""
_UPSERT_EDGE_SQL: Final[str] = """
INSERT OR REPLACE INTO graph_edges (
    graph_namespace, edge_id, source_id, target_id, edge_kind, edge_role, doc_sha256, edge_json
) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
"""
_QUERY_KIND_ALL_SQL: Final[str] = """
SELECT vertex_json FROM graph_vertices
WHERE graph_namespace = ? AND node_kind = ?
ORDER BY node_id ASC LIMIT ?
"""
_QUERY_KIND_SUB_SQL: Final[str] = """
SELECT vertex_json FROM graph_vertices
WHERE graph_namespace = ? AND node_kind = ? AND node_subtype = ?
ORDER BY node_id ASC LIMIT ?
"""
_QUERY_XKEY_SQL: Final[str] = """
SELECT v.vertex_json
FROM graph_vertex_external_keys k
JOIN graph_vertices v
  ON v.graph_namespace = k.graph_namespace AND v.node_id = k.node_id
WHERE k.graph_namespace = ? AND k.external_key = ?
ORDER BY k.node_id ASC LIMIT ?
"""
_QUERY_OUT_ALL_SQL: Final[str] = """
SELECT edge_json FROM graph_edges
WHERE graph_namespace = ? AND source_id = ?
ORDER BY edge_id ASC LIMIT ?
"""
_QUERY_OUT_KIND_SQL: Final[str] = """
SELECT edge_json FROM graph_edges
WHERE graph_namespace = ? AND source_id = ? AND edge_kind = ?
ORDER BY edge_id ASC LIMIT ?
"""
_QUERY_IN_ALL_SQL: Final[str] = """
SELECT edge_json FROM graph_edges
WHERE graph_namespace = ? AND target_id = ?
ORDER BY edge_id ASC LIMIT ?
"""
_QUERY_IN_KIND_SQL: Final[str] = """
SELECT edge_json FROM graph_edges
WHERE graph_namespace = ? AND target_id = ? AND edge_kind = ?
ORDER BY edge_id ASC LIMIT ?
"""
_SELECT_OVERLAY_VER_SQL: Final[str] = """
SELECT version FROM graph_overlay_meta WHERE graph_namespace = ?
"""
_INSERT_OVERLAY_VER_SQL: Final[str] = """
INSERT INTO graph_overlay_meta (graph_namespace, version, updated_at_epoch_ms) VALUES (?, ?, ?)
"""
_UPDATE_OVERLAY_VER_SQL: Final[str] = """
UPDATE graph_overlay_meta
SET version = ?, updated_at_epoch_ms = ?
WHERE graph_namespace = ? AND version = ?
"""


@dataclass(frozen=True)
class _SqliteGraphConfig:
    db_path: ContainedPath
    artifact_lake: ArtifactLakePort
    timeout_sec: int


def _verify_subgraph_spans_against_lake(
    subgraph: StoredDocumentSubgraph,
    lake: ArtifactLakePort,
) -> None:
    ref = lake.head_blob(subgraph.doc_sha256)
    if ref is None:
        return
    for vertex in subgraph.vertices:
        for span in vertex.provenance_spans:
            if not is_valid_byte_span(span.start_byte, span.end_byte, ref.size_bytes):
                msg = (
                    f"Vertex '{vertex.node_id}' ProvenanceSpan [{span.start_byte}, "
                    f"{span.end_byte}) exceeds byte ceiling ({ref.size_bytes}) "
                    f"for '{subgraph.doc_sha256}'."
                )
                raise ValueError(msg)


def _assert_no_foreign_doc_collisions(
    conn: sqlite3.Connection,
    subgraph: StoredDocumentSubgraph,
) -> None:
    ns = subgraph.graph_namespace
    for vertex in subgraph.vertices:
        row = conn.execute(_SELECT_VERTEX_SQL, (ns, vertex.node_id)).fetchone()
        if row is not None and row[1] != subgraph.doc_sha256:
            msg = f"Vertex '{vertex.node_id}' already exists under another stratum in '{ns}'."
            raise ValueError(msg)
    for edge in subgraph.edges:
        e_row = conn.execute(_SELECT_EDGE_DOC_SQL, (ns, edge.edge_id)).fetchone()
        if e_row is not None and e_row[0] != subgraph.doc_sha256:
            msg = f"Edge '{edge.edge_id}' already exists under another stratum in '{ns}'."
            raise ValueError(msg)


def _assert_no_gd_immutability_collisions(
    conn: sqlite3.Connection,
    graph_namespace: str,
    vertices: Sequence[GraphVertexRecord],
    edges: Sequence[GraphEdgeRecord],
) -> None:
    for vertex in vertices:
        row = conn.execute(_SELECT_VERTEX_SQL, (graph_namespace, vertex.node_id)).fetchone()
        if row is not None and row[1] is not None:
            msg = (
                f"Overlay cannot overwrite immutable G_d vertex '{vertex.node_id}' "
                f"(sealed by doc_sha256='{row[1]}')."
            )
            raise ValueError(msg)
    for edge in edges:
        e_row = conn.execute(_SELECT_EDGE_DOC_SQL, (graph_namespace, edge.edge_id)).fetchone()
        if e_row is not None and e_row[0] is not None:
            msg = (
                f"Overlay cannot overwrite immutable G_d edge '{edge.edge_id}' "
                f"(sealed by doc_sha256='{e_row[0]}')."
            )
            raise ValueError(msg)


def _write_vertices_and_edges(
    conn: sqlite3.Connection,
    vertices: Sequence[GraphVertexRecord],
    edges: Sequence[GraphEdgeRecord],
) -> None:
    for vertex in vertices:
        conn.execute(_DELETE_VERTEX_XKEYS_SQL, (vertex.graph_namespace, vertex.node_id))
        conn.execute(
            _UPSERT_VERTEX_SQL,
            (
                vertex.graph_namespace,
                vertex.node_id,
                vertex.doc_sha256,
                vertex.node_kind,
                vertex.node_subtype,
                vertex.canonical_label,
                vertex.model_dump_json(),
            ),
        )
        for xkey in vertex.external_keys:
            conn.execute(
                _INSERT_VERTEX_XKEY_SQL,
                (vertex.graph_namespace, xkey, vertex.node_id),
            )
    for edge in edges:
        conn.execute(
            _UPSERT_EDGE_SQL,
            (
                edge.graph_namespace,
                edge.edge_id,
                edge.source_id,
                edge.target_id,
                edge.edge_kind,
                edge.edge_role,
                edge.doc_sha256,
                edge.model_dump_json(),
            ),
        )


def _apply_overlay_cas_version(
    conn: sqlite3.Connection,
    graph_namespace: str,
    expected_version: int,
    new_version: int,
    updated_at_epoch_ms: int,
) -> None:
    if expected_version == 0:
        try:
            conn.execute(
                _INSERT_OVERLAY_VER_SQL,
                (graph_namespace, new_version, updated_at_epoch_ms),
            )
        except sqlite3.IntegrityError as exc:
            msg = f"Overlay CAS create conflict on '{graph_namespace}' at expected_version=0."
            raise CasConflictError(msg) from exc
        return
    cursor = conn.execute(
        _UPDATE_OVERLAY_VER_SQL,
        (new_version, updated_at_epoch_ms, graph_namespace, expected_version),
    )
    if cursor.rowcount != 1:
        msg = (
            f"Overlay CAS conflict on '{graph_namespace}': "
            f"expected_version={expected_version} did not match active row."
        )
        raise CasConflictError(msg)


class _SqliteCorpusGraphQueries:
    """Read-only indexed query plane for ``LocalSqliteCorpusGraph``."""

    def __init__(self, cfg: _SqliteGraphConfig) -> None:
        self._cfg: _SqliteGraphConfig = cfg

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(
            self._cfg.db_path.resolved_path,
            timeout=float(self._cfg.timeout_sec),
        )

    @jezz_callable
    def get_document_subgraph(
        self,
        graph_namespace: IdentifierStr,
        doc_sha256: Sha256HexStr,
    ) -> StoredDocumentSubgraph | None:
        """Retrieve a sealed ``StoredDocumentSubgraph`` for ``(graph_namespace, doc_sha256)``."""
        with contextlib.closing(self._connect()) as conn:
            row = conn.execute(
                _SELECT_SUBGRAPH_SHA_SQL,
                (graph_namespace, doc_sha256),
            ).fetchone()
        if row is None:
            return None
        blob = self._cfg.artifact_lake.get_blob(str(row[0]))
        return StoredDocumentSubgraph.model_validate_json(blob.decode("utf-8"))

    @jezz_callable
    def get_vertex(
        self,
        graph_namespace: IdentifierStr,
        node_id: IdentifierStr,
    ) -> GraphVertexRecord | None:
        """Fetch vertex ``node_id`` in ``graph_namespace`` or ``None`` if absent."""
        with contextlib.closing(self._connect()) as conn:
            row = conn.execute(_SELECT_VERTEX_SQL, (graph_namespace, node_id)).fetchone()
        if row is None:
            return None
        return GraphVertexRecord.model_validate_json(str(row[0]))

    @jezz_callable
    def query_vertices_by_kind(
        self,
        graph_namespace: IdentifierStr,
        node_kind: IdentifierStr,
        *,
        node_subtype: OptionalShortText = "",
        limit: BoundedGraphQueryLimit = 100,
    ) -> tuple[GraphVertexRecord, ...]:
        """Query vertices matching ``node_kind`` (and optional ``node_subtype``) sorted by ID."""
        clamped = clamp_graph_query_limit(limit)
        with contextlib.closing(self._connect()) as conn:
            cursor = (
                conn.execute(
                    _QUERY_KIND_SUB_SQL, (graph_namespace, node_kind, node_subtype, clamped)
                )
                if node_subtype
                else conn.execute(_QUERY_KIND_ALL_SQL, (graph_namespace, node_kind, clamped))
            )
            rows = cursor.fetchmany(clamped)
        return tuple(GraphVertexRecord.model_validate_json(str(r[0])) for r in rows)

    @jezz_callable
    def query_vertices_by_external_key(
        self,
        graph_namespace: IdentifierStr,
        external_key: ShortText,
        *,
        limit: BoundedGraphQueryLimit = 100,
    ) -> tuple[GraphVertexRecord, ...]:
        """Query vertices matching canonical ``external_key`` sorted ascending by ``node_id``."""
        cleaned = external_key.strip()
        if not cleaned:
            return ()
        clamped = clamp_graph_query_limit(limit)
        with contextlib.closing(self._connect()) as conn:
            rows = conn.execute(
                _QUERY_XKEY_SQL,
                (graph_namespace, cleaned, clamped),
            ).fetchmany(clamped)
        return tuple(GraphVertexRecord.model_validate_json(str(r[0])) for r in rows)

    @jezz_callable
    def query_edges(
        self,
        graph_namespace: IdentifierStr,
        node_id: IdentifierStr,
        *,
        direction: GraphTraversalDirection = GraphTraversalDirection.OUTBOUND,
        edge_kind: OptionalShortText = "",
        limit: BoundedGraphQueryLimit = 100,
    ) -> tuple[GraphEdgeRecord, ...]:
        """Query directed edges incident to ``node_id`` sorted ascending by ``edge_id``."""
        clamped = clamp_graph_query_limit(limit)
        is_out = direction == GraphTraversalDirection.OUTBOUND
        sql = (
            (_QUERY_OUT_KIND_SQL if edge_kind else _QUERY_OUT_ALL_SQL)
            if is_out
            else (_QUERY_IN_KIND_SQL if edge_kind else _QUERY_IN_ALL_SQL)
        )
        params = (
            (graph_namespace, node_id, edge_kind, clamped)
            if edge_kind
            else (graph_namespace, node_id, clamped)
        )
        with contextlib.closing(self._connect()) as conn:
            rows = conn.execute(sql, params).fetchmany(clamped)
        return tuple(GraphEdgeRecord.model_validate_json(str(r[0])) for r in rows)


class LocalSqliteCorpusGraph(_SqliteCorpusGraphQueries):
    """Confined WAL-mode SQLite + CAS lake ``CorpusGraphPort`` adapter (INV-BDK-GRAPH-003)."""

    @jezz_callable
    def __init__(
        self,
        db_path: ContainedPath,
        artifact_lake: Annotated[ArtifactLakePort, InstanceGuard(object)],
        *,
        timeout_sec: BoundedSdkTimeoutSec = 15,
    ) -> None:
        """Initialize WAL-mode SQLite property-graph tables under ``db_path``."""
        super().__init__(
            _SqliteGraphConfig(
                db_path=db_path,
                artifact_lake=artifact_lake,
                timeout_sec=clamp_timeout_sec(timeout_sec),
            )
        )
        self._cfg.db_path.resolved_path.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.closing(self._connect()) as conn, conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            for stmt in _SCHEMA_STMTS:
                conn.execute(stmt)

    @jezz_callable
    def put_document_subgraph(
        self,
        subgraph: StoredDocumentSubgraph,
    ) -> ArtifactWriteReceipt:
        """Seal and index an immutable per-document subgraph (G_d) idempotently."""
        _verify_subgraph_spans_against_lake(subgraph, self._cfg.artifact_lake)
        blob_bytes = serialize_canonical_subgraph(subgraph)
        subgraph_sha = compute_sha256_hex(blob_bytes)
        with contextlib.closing(self._connect()) as conn, conn:
            existing = conn.execute(
                _SELECT_SUBGRAPH_SHA_SQL,
                (subgraph.graph_namespace, subgraph.doc_sha256),
            ).fetchone()
            if existing is not None:
                if str(existing[0]) != subgraph_sha:
                    msg = (
                        f"Subgraph ({subgraph.graph_namespace}, {subgraph.doc_sha256}) was "
                        f"already sealed with SHA-256 '{existing[0]}' (got '{subgraph_sha}')."
                    )
                    raise ValueError(msg)
                return self._cfg.artifact_lake.put_blob(blob_bytes, media_type="application/json")
            _assert_no_foreign_doc_collisions(conn, subgraph)
            receipt = self._cfg.artifact_lake.put_blob(blob_bytes, media_type="application/json")
            conn.execute(
                _INSERT_SUBGRAPH_SQL,
                (subgraph.graph_namespace, subgraph.doc_sha256, subgraph_sha),
            )
            _write_vertices_and_edges(conn, subgraph.vertices, subgraph.edges)
        return receipt

    @jezz_callable
    def get_overlay_version(
        self,
        graph_namespace: IdentifierStr,
    ) -> BoundedCasVersion:
        """Return active optimistic-CAS overlay version for ``graph_namespace`` (0 if empty)."""
        with contextlib.closing(self._connect()) as conn:
            row = conn.execute(_SELECT_OVERLAY_VER_SQL, (graph_namespace,)).fetchone()
        return int(row[0]) if row is not None else 0

    @jezz_callable
    def upsert_overlay_batch_cas(
        self,
        graph_namespace: IdentifierStr,
        vertices: Annotated[Sequence[GraphVertexRecord], Field(max_length=4096)],
        edges: Annotated[Sequence[GraphEdgeRecord], Field(max_length=8192)],
        *,
        expected_version: BoundedCasVersion,
        updated_at_epoch_ms: NonNegativeInt,
    ) -> PositiveCasVersion:
        """Conditionally upsert corpus-overlay (G_Sigma) records without mutating G_d."""
        validate_overlay_batch_records(graph_namespace, vertices, edges)
        with contextlib.closing(self._connect()) as conn, conn:
            row = conn.execute(_SELECT_OVERLAY_VER_SQL, (graph_namespace,)).fetchone()
            current_ver = int(row[0]) if row is not None else 0
            if not admits_cas_transition(current_ver, expected_version):
                msg = (
                    f"Overlay CAS conflict on '{graph_namespace}': "
                    f"expected_version={expected_version}, active_version={current_ver}."
                )
                raise CasConflictError(msg)
            _assert_no_gd_immutability_collisions(conn, graph_namespace, vertices, edges)
            new_ver = next_cas_version(current_ver)
            _apply_overlay_cas_version(
                conn,
                graph_namespace,
                expected_version,
                new_ver,
                updated_at_epoch_ms,
            )
            _write_vertices_and_edges(conn, vertices, edges)
        return new_ver
