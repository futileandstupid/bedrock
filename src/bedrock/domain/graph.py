"""Domain-agnostic indexed property-graph schemas and deductive Z3 bounds (INV-BDK-GRAPH-001)."""

import json
from collections.abc import Sequence
from enum import StrEnum
from typing import Annotated, Final, Self

import icontract
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    WIRE_TUPLE_VALIDATOR,
    BoundedInt,
    BoundedText,
    FiniteFloat,
    IdentifierStr,
    ShortText,
    jezz_callable,
)
from pydantic import BaseModel, Field, field_validator, model_validator

from bedrock.domain.schemas import ProvenanceSpan
from bedrock.domain.uris import BoundedBlobBytes, Sha256HexStr

MIN_GRAPH_QUERY_LIMIT: Final[int] = 1
MAX_GRAPH_QUERY_LIMIT: Final[int] = 500

type BoundedGraphQueryLimit = Annotated[int, Field(ge=1, le=500)]
type OptionalShortText = Annotated[str, Field(max_length=1024)]


@jezz_callable
@icontract.require(lambda raw_limit: -1_000_000_000_000_000 <= raw_limit <= 1_000_000_000_000_000)
@icontract.ensure(
    lambda raw_limit, result: (
        1 <= result <= 500
        and (
            (raw_limit < 1 and result == 1)
            or (raw_limit > 500 and result == 500)
            or (1 <= raw_limit <= 500 and result == raw_limit)
        )
    )
)
def clamp_graph_query_limit(raw_limit: BoundedInt) -> BoundedGraphQueryLimit:
    """Clamp integer property-graph query limits into ``[1, 500]`` (INV-BDK-GRAPH-004)."""
    if raw_limit < 1:
        return 1
    if raw_limit > 500:
        return 500
    return raw_limit


class GraphTraversalDirection(StrEnum):
    """Directed edge traversal orientation queried via ``CorpusGraphPort.query_edges``."""

    OUTBOUND = "outbound"
    INBOUND = "inbound"


def _normalize_unique_external_keys(keys: tuple[str, ...]) -> tuple[str, ...]:
    normalized: list[str] = []
    seen: set[str] = set()
    for raw_key in keys:
        cleaned = raw_key.strip()
        if not cleaned:
            msg = "GraphVertexRecord external_keys entries must be non-blank."
            raise ValueError(msg)
        if cleaned in seen:
            msg = f"GraphVertexRecord external_keys contains duplicate key '{cleaned}'."
            raise ValueError(msg)
        seen.add(cleaned)
        normalized.append(cleaned)
    return tuple(normalized)


def _validate_vertex_provenance(
    node_id: str,
    doc_sha256: str | None,
    spans: tuple[ProvenanceSpan, ...],
) -> None:
    for span in spans:
        if span.end_byte <= span.start_byte:
            msg = (
                f"GraphVertexRecord '{node_id}' requires non-empty ProvenanceSpan "
                f"(got [{span.start_byte}, {span.end_byte}))."
            )
            raise ValueError(msg)
    if doc_sha256 is None:
        return
    if not spans:
        msg = (
            f"Per-document GraphVertexRecord '{node_id}' (doc_sha256={doc_sha256}) "
            "requires at least one ProvenanceSpan."
        )
        raise ValueError(msg)
    for span in spans:
        if span.artifact_sha256 != doc_sha256:
            msg = (
                f"GraphVertexRecord '{node_id}' span artifact_sha256 "
                f"('{span.artifact_sha256}') mismatches doc_sha256 ('{doc_sha256}')."
            )
            raise ValueError(msg)


class GraphVertexRecord(BaseModel):
    """Immutable per-document (G_d) or corpus-overlay (G_Sigma) property-graph vertex."""

    model_config = STRICT_FROZEN_CONFIG

    node_id: IdentifierStr
    graph_namespace: IdentifierStr
    doc_sha256: Sha256HexStr | None = None
    node_kind: IdentifierStr
    node_subtype: IdentifierStr
    canonical_label: ShortText
    external_keys: Annotated[
        tuple[ShortText, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=128),
    ] = ()
    provenance_spans: Annotated[
        tuple[ProvenanceSpan, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=128),
    ] = ()
    payload_json: BoundedText = "{}"

    @field_validator("external_keys", mode="after")
    @classmethod
    def _validate_external_keys(cls, keys: tuple[str, ...]) -> tuple[str, ...]:
        return _normalize_unique_external_keys(keys)

    @model_validator(mode="after")
    def _enforce_stratum_provenance(self) -> Self:
        _validate_vertex_provenance(self.node_id, self.doc_sha256, self.provenance_spans)
        return self


class GraphEdgeRecord(BaseModel):
    """Directed typed property-graph edge within G_d or across G_Sigma."""

    model_config = STRICT_FROZEN_CONFIG

    edge_id: IdentifierStr
    graph_namespace: IdentifierStr
    source_id: IdentifierStr
    target_id: IdentifierStr
    edge_kind: IdentifierStr
    edge_role: OptionalShortText = ""
    doc_sha256: Sha256HexStr | None = None
    payload_json: BoundedText = "{}"


def _validate_subgraph_vertices(
    graph_namespace: str,
    doc_sha256: str,
    vertices: tuple[GraphVertexRecord, ...],
) -> set[str]:
    seen_ids: set[str] = set()
    for vertex in vertices:
        if vertex.node_id in seen_ids:
            msg = f"StoredDocumentSubgraph contains duplicate vertex node_id '{vertex.node_id}'."
            raise ValueError(msg)
        if vertex.graph_namespace != graph_namespace or vertex.doc_sha256 != doc_sha256:
            msg = (
                f"Vertex '{vertex.node_id}' ({vertex.graph_namespace}, {vertex.doc_sha256}) "
                f"mismatches StoredDocumentSubgraph ({graph_namespace}, {doc_sha256})."
            )
            raise ValueError(msg)
        seen_ids.add(vertex.node_id)
    return seen_ids


def _validate_subgraph_edges(
    graph_namespace: str,
    doc_sha256: str,
    edges: tuple[GraphEdgeRecord, ...],
    vertex_ids: set[str],
) -> None:
    seen_edges: set[str] = set()
    for edge in edges:
        if edge.edge_id in seen_edges:
            msg = f"StoredDocumentSubgraph contains duplicate edge_id '{edge.edge_id}'."
            raise ValueError(msg)
        if edge.graph_namespace != graph_namespace or edge.doc_sha256 != doc_sha256:
            msg = (
                f"Edge '{edge.edge_id}' ({edge.graph_namespace}, {edge.doc_sha256}) "
                f"mismatches StoredDocumentSubgraph ({graph_namespace}, {doc_sha256})."
            )
            raise ValueError(msg)
        if edge.source_id not in vertex_ids or edge.target_id not in vertex_ids:
            msg = (
                f"Intra-document edge '{edge.edge_id}' endpoints "
                f"('{edge.source_id}' -> '{edge.target_id}') must exist in subgraph vertices."
            )
            raise ValueError(msg)
        seen_edges.add(edge.edge_id)


class StoredDocumentSubgraph(BaseModel):
    """Immutable content-addressed per-artifact subgraph bundle (G_d) (INV-BDK-GRAPH-002)."""

    model_config = STRICT_FROZEN_CONFIG

    graph_namespace: IdentifierStr
    doc_sha256: Sha256HexStr
    vertices: Annotated[
        tuple[GraphVertexRecord, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(min_length=1, max_length=4096),
    ]
    edges: Annotated[
        tuple[GraphEdgeRecord, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=8192),
    ] = ()

    @model_validator(mode="after")
    def _enforce_subgraph_closure(self) -> Self:
        vertex_ids = _validate_subgraph_vertices(
            self.graph_namespace,
            self.doc_sha256,
            self.vertices,
        )
        _validate_subgraph_edges(
            self.graph_namespace,
            self.doc_sha256,
            self.edges,
            vertex_ids,
        )
        return self


class GraphVertexSearchHit(BaseModel):
    """Ranked BM25 + vector hybrid candidate vertex match (INV-BDK-GRAPH-004)."""

    model_config = STRICT_FROZEN_CONFIG

    vertex: GraphVertexRecord
    lexical_score: FiniteFloat
    vector_score: FiniteFloat
    fused_score: FiniteFloat


@jezz_callable
def serialize_canonical_subgraph(subgraph: StoredDocumentSubgraph) -> BoundedBlobBytes:
    """Serialize ``subgraph`` into deterministic compact UTF-8 JSON bytes for lake storage."""
    canonical = json.dumps(
        subgraph.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return canonical.encode("utf-8")


@jezz_callable
def validate_overlay_batch_records(
    graph_namespace: IdentifierStr,
    vertices: Annotated[Sequence[GraphVertexRecord], Field(max_length=4096)],
    edges: Annotated[Sequence[GraphEdgeRecord], Field(max_length=8192)],
) -> None:
    """Validate that overlay (G_Sigma) batch vertices and edges match ``graph_namespace``."""
    seen_v: set[str] = set()
    for vertex in vertices:
        if vertex.graph_namespace != graph_namespace:
            msg = f"Overlay vertex '{vertex.node_id}' mismatches namespace '{graph_namespace}'."
            raise ValueError(msg)
        if vertex.doc_sha256 is not None:
            msg = f"Overlay vertex '{vertex.node_id}' requires doc_sha256=None."
            raise ValueError(msg)
        if vertex.node_id in seen_v:
            msg = f"Overlay batch contains duplicate vertex node_id '{vertex.node_id}'."
            raise ValueError(msg)
        seen_v.add(vertex.node_id)
    seen_e: set[str] = set()
    for edge in edges:
        if edge.graph_namespace != graph_namespace:
            msg = f"Overlay edge '{edge.edge_id}' mismatches namespace '{graph_namespace}'."
            raise ValueError(msg)
        if edge.doc_sha256 is not None:
            msg = f"Overlay edge '{edge.edge_id}' requires doc_sha256=None."
            raise ValueError(msg)
        if edge.edge_id in seen_e:
            msg = f"Overlay batch contains duplicate edge_id '{edge.edge_id}'."
            raise ValueError(msg)
        seen_e.add(edge.edge_id)
