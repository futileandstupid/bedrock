"""Hexagonal port protocols for ``bedrock`` lake, operational state, and hybrid index."""

from collections.abc import Sequence
from typing import Annotated, Protocol, runtime_checkable

from jezz.guards import BoundedText, FiniteFloat, IdentifierStr, NonNegativeInt, ShortText
from pydantic import Field

from bedrock.domain.bounds import BoundedCasVersion, BoundedSpillPreviewBytes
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
