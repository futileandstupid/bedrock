"""Hexagonal port protocols for ``bedrock`` lake, operational state, index, and corpus graph."""

from collections.abc import Sequence
from typing import Annotated, Protocol, runtime_checkable

from jezz.guards import BoundedText, FiniteFloat, IdentifierStr, NonNegativeInt, ShortText
from pydantic import Field

from bedrock.domain.bounds import (
    BoundedCasVersion,
    BoundedSpillPreviewBytes,
    PositiveCasVersion,
)
from bedrock.domain.graph import (
    BoundedGraphQueryLimit,
    GraphEdgeRecord,
    GraphTraversalDirection,
    GraphVertexRecord,
    OptionalShortText,
    StoredDocumentSubgraph,
)
from bedrock.domain.schemas import (
    ArtifactWriteReceipt,
    BoundedInlineStateBytes,
    EmbeddingVectorTuple,
    HybridSearchHit,
    IndexedPassage,
    ToolOutputSpillReceipt,
    VersionedStateRecord,
)
from bedrock.domain.uris import ArtifactRef, BoundedBlobBytes, Sha256HexStr

type BoundedSearchTopK = Annotated[int, Field(ge=1, le=200)]
type BoundedKeyPageLimit = Annotated[int, Field(ge=1, le=1000)]


@runtime_checkable
class ArtifactLakePort(Protocol):
    """Content-addressed blob and tool-output spill port (Local CAS or AWS S3)."""

    def put_blob(
        self,
        payload: BoundedBlobBytes,
        *,
        media_type: ShortText = "application/octet-stream",
    ) -> ArtifactWriteReceipt:
        """Persist ``payload`` under its SHA-256 digest and return an idempotent receipt."""
        ...

    def get_blob(self, sha256_hex: Sha256HexStr) -> BoundedBlobBytes:
        """Retrieve and verify blob bytes matching ``sha256_hex`` (INV-STG2-001)."""
        ...

    def head_blob(self, sha256_hex: Sha256HexStr) -> ArtifactRef | None:
        """Return ``ArtifactRef`` metadata if ``sha256_hex`` exists, else ``None``."""
        ...

    def spill_tool_output(
        self,
        raw_text: BoundedText,
        *,
        preview_bytes: BoundedSpillPreviewBytes = 4096,
    ) -> ToolOutputSpillReceipt:
        """Persist oversized tool output as a verified blob and return a bounded preview."""
        ...


@runtime_checkable
class OperationalStatePort(Protocol):
    """Optimistic-CAS state, watermark, and Monty CBOR snapshot port (SQLite or DynamoDB)."""

    def get_state(
        self,
        namespace: IdentifierStr,
        state_key: IdentifierStr,
    ) -> VersionedStateRecord | None:
        """Fetch active ``VersionedStateRecord`` for ``(namespace, state_key)`` or ``None``."""
        ...

    def put_state_cas(
        self,
        namespace: IdentifierStr,
        state_key: IdentifierStr,
        payload_bytes: BoundedInlineStateBytes,
        *,
        expected_version: BoundedCasVersion,
        updated_at_epoch_ms: NonNegativeInt,
        spill_artifact_uri: ShortText | None = None,
    ) -> VersionedStateRecord:
        """Conditionally advance state from ``expected_version`` to ``expected_version + 1``."""
        ...

    def list_namespace_keys(
        self,
        namespace: IdentifierStr,
        *,
        limit: BoundedKeyPageLimit = 100,
    ) -> tuple[IdentifierStr, ...]:
        """Return lexicographically ordered ``state_key`` identifiers in ``namespace``."""
        ...


@runtime_checkable
class HybridIndexPort(Protocol):
    """Combined BM25 lexical and vector similarity retrieval port (LanceDB)."""

    def upsert_passages(
        self,
        passages: Annotated[Sequence[IndexedPassage], Field(max_length=1000)],
    ) -> NonNegativeInt:
        """Upsert provenance-bound ``IndexedPassage`` rows and return committed count."""
        ...

    def search_hybrid(
        self,
        corpus_namespace: IdentifierStr,
        query_text: ShortText,
        *,
        query_embedding: EmbeddingVectorTuple = (),
        top_k: BoundedSearchTopK = 10,
        lexical_weight: FiniteFloat = 0.5,
    ) -> tuple[HybridSearchHit, ...]:
        """Execute hybrid BM25 + vector search ordered descending by ``fused_score``."""
        ...


@runtime_checkable
class CorpusGraphPort(Protocol):
    """Two-stratum indexed property-graph port (Local SQLite/CAS or AWS DynamoDB/S3)."""

    def put_document_subgraph(
        self,
        subgraph: StoredDocumentSubgraph,
    ) -> ArtifactWriteReceipt:
        """Seal and index an immutable per-document subgraph (G_d) idempotently."""
        ...

    def get_document_subgraph(
        self,
        graph_namespace: IdentifierStr,
        doc_sha256: Sha256HexStr,
    ) -> StoredDocumentSubgraph | None:
        """Retrieve a sealed ``StoredDocumentSubgraph`` for ``(graph_namespace, doc_sha256)``."""
        ...

    def get_vertex(
        self,
        graph_namespace: IdentifierStr,
        node_id: IdentifierStr,
    ) -> GraphVertexRecord | None:
        """Fetch vertex ``node_id`` in ``graph_namespace`` or ``None`` if absent."""
        ...

    def query_vertices_by_kind(
        self,
        graph_namespace: IdentifierStr,
        node_kind: IdentifierStr,
        *,
        node_subtype: OptionalShortText = "",
        limit: BoundedGraphQueryLimit = 100,
    ) -> tuple[GraphVertexRecord, ...]:
        """Query vertices matching ``node_kind`` (and optional ``node_subtype``) sorted by ID."""
        ...

    def query_vertices_by_external_key(
        self,
        graph_namespace: IdentifierStr,
        external_key: ShortText,
        *,
        limit: BoundedGraphQueryLimit = 100,
    ) -> tuple[GraphVertexRecord, ...]:
        """Query vertices matching canonical ``external_key`` sorted ascending by ``node_id``."""
        ...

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
        ...

    def get_overlay_version(
        self,
        graph_namespace: IdentifierStr,
    ) -> BoundedCasVersion:
        """Return active optimistic-CAS overlay version for ``graph_namespace`` (0 if empty)."""
        ...

    def upsert_overlay_batch_cas(
        self,
        graph_namespace: IdentifierStr,
        vertices: Sequence[GraphVertexRecord],
        edges: Sequence[GraphEdgeRecord],
        *,
        expected_version: BoundedCasVersion,
        updated_at_epoch_ms: NonNegativeInt,
    ) -> PositiveCasVersion:
        """Conditionally upsert corpus-overlay (G_Sigma) records without mutating G_d."""
        ...
