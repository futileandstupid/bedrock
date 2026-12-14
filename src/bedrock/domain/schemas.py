"""Closed frozen Pydantic v2 domain schemas for ``bedrock`` lake, state, and hybrid index."""

from typing import Annotated, Self

from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    WIRE_TUPLE_VALIDATOR,
    BoundedText,
    FiniteFloat,
    IdentifierStr,
    NonNegativeInt,
    ShortText,
)
from pydantic import BaseModel, Field, model_validator

from bedrock.domain.bounds import PositiveCasVersion
from bedrock.domain.uris import Sha256HexStr

type BoundedInlineStateBytes = Annotated[bytes, Field(max_length=262_144)]
type EmbeddingVectorTuple = Annotated[
    tuple[FiniteFloat, ...],
    WIRE_TUPLE_VALIDATOR,
    Field(max_length=4096),
]


class CasConflictError(ValueError):
    """Raised when an optimistic compare-and-swap expected_version mismatches active state."""


class ArtifactWriteReceipt(BaseModel):
    """Immutable receipt emitted after persisting a content-addressed blob (INV-STG2-001)."""

    model_config = STRICT_FROZEN_CONFIG

    artifact_uri: ShortText
    sha256_hex: Sha256HexStr
    size_bytes: NonNegativeInt
    media_type: ShortText = "application/octet-stream"
    deduplicated: bool = False


class ToolOutputSpillReceipt(BaseModel):
    """Oversized tool-output spill receipt returned to WrapToolExecuteHandler (INV-STG1-005)."""

    model_config = STRICT_FROZEN_CONFIG

    artifact_uri: ShortText
    sha256_hex: Sha256HexStr
    total_bytes: NonNegativeInt
    preview_text: BoundedText
    truncated: bool


class VersionedStateRecord(BaseModel):
    """CAS-versioned operational state, watermark, or Monty CBOR VM snapshot (INV-STG2-002)."""

    model_config = STRICT_FROZEN_CONFIG

    namespace: IdentifierStr
    state_key: IdentifierStr
    version: PositiveCasVersion
    payload_bytes: BoundedInlineStateBytes
    payload_sha256: Sha256HexStr
    updated_at_epoch_ms: NonNegativeInt
    spill_artifact_uri: ShortText | None = None


class ProvenanceSpan(BaseModel):
    """Immutable byte-span reference resolving an indexed passage to ArtifactLakePort."""

    model_config = STRICT_FROZEN_CONFIG

    artifact_uri: ShortText
    artifact_sha256: Sha256HexStr
    start_byte: NonNegativeInt
    end_byte: NonNegativeInt

    @model_validator(mode="after")
    def _enforce_monotonic_byte_span(self) -> Self:
        if self.start_byte > self.end_byte:
            msg = (
                f"ProvenanceSpan start_byte ({self.start_byte}) exceeds end_byte ({self.end_byte})."
            )
            raise ValueError(msg)
        return self


class IndexedPassage(BaseModel):
    """Searchable corpus passage bound to an immutable ArtifactLakePort provenance span."""

    model_config = STRICT_FROZEN_CONFIG

    passage_id: IdentifierStr
    corpus_namespace: IdentifierStr
    text: BoundedText
    provenance: ProvenanceSpan
    embedding: EmbeddingVectorTuple = ()


class HybridSearchHit(BaseModel):
    """Ranked BM25 + vector hybrid retrieval match returned by HybridIndexPort."""

    model_config = STRICT_FROZEN_CONFIG

    passage: IndexedPassage
    lexical_score: FiniteFloat
    vector_score: FiniteFloat
    fused_score: FiniteFloat
