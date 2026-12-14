"""LanceDB hybrid BM25 + vector ranking and provenance closure tests (INV-008)."""

from pathlib import Path

import pytest
from jezz.guards import ContainedPath

from bedrock.domain import (
    HybridIndexPort,
    IndexedPassage,
    ProvenanceSpan,
    compute_sha256_hex,
)
from bedrock.index import LanceHybridIndex
from bedrock.local import LocalCasArtifactLake


def _build_span_passage(
    full_doc: bytes,
    uri: str,
    sha_hex: str,
    passage_id: str,
    sub_text: str,
    embedding: tuple[float, ...],
) -> IndexedPassage:
    sub_bytes = sub_text.encode("utf-8")
    start = full_doc.index(sub_bytes)
    end = start + len(sub_bytes)
    return IndexedPassage(
        passage_id=passage_id,
        corpus_namespace="research",
        text=sub_text,
        provenance=ProvenanceSpan(
            artifact_uri=uri,
            artifact_sha256=sha_hex,
            start_byte=start,
            end_byte=end,
        ),
        embedding=embedding,
    )


def test_hybrid_index_provenance_and_ranking(tmp_path: Path) -> None:
    """INV-008: LanceHybridIndex fuses BM25 + vector scores and closes ProvenanceSpan bytes."""
    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "cas_lake"))
    seg_a = "monty cbor bytecode checkpointing deterministic sandbox"
    seg_b = "neural semantic vector retrieval dense embedding representation"
    seg_c = "dynamo optimistic compare and swap conditional transition"
    corpus_bytes = f"{seg_a}\n{seg_b}\n{seg_c}\n".encode()
    receipt = lake.put_blob(corpus_bytes, media_type="text/plain; charset=utf-8")

    index = LanceHybridIndex(
        ContainedPath.from_parts(tmp_path, "lancedb_nvme"),
        table_name="passages",
        artifact_lake=lake,
    )
    assert isinstance(index, HybridIndexPort)
    assert index.upsert_passages(()) == 0

    p_a = _build_span_passage(
        corpus_bytes, receipt.artifact_uri, receipt.sha256_hex, "psg-a", seg_a, (0.0, 1.0, 0.0)
    )
    p_b = _build_span_passage(
        corpus_bytes, receipt.artifact_uri, receipt.sha256_hex, "psg-b", seg_b, (1.0, 0.0, 0.0)
    )
    p_c = _build_span_passage(
        corpus_bytes, receipt.artifact_uri, receipt.sha256_hex, "psg-c", seg_c, (0.0, 0.0, 1.0)
    )
    p_other = IndexedPassage(
        passage_id="psg-other",
        corpus_namespace="other_ns",
        text=seg_a,
        provenance=p_a.provenance,
        embedding=(1.0, 0.0, 0.0),
    )
    assert index.upsert_passages((p_a, p_b, p_c, p_other)) == 4
    assert index.upsert_passages((p_a,)) == 1

    lexical_hits = index.search_hybrid(
        "research",
        "monty cbor checkpointing",
        query_embedding=(1.0, 0.0, 0.0),
        top_k=3,
        lexical_weight=0.85,
    )
    assert len(lexical_hits) == 3
    assert lexical_hits[0].passage.passage_id == "psg-a"
    assert lexical_hits[0].fused_score >= lexical_hits[1].fused_score
    assert index.resolve_provenance_slice(lexical_hits[0].passage.provenance) == seg_a.encode(
        "utf-8"
    )

    vector_hits = index.search_hybrid(
        "research",
        "monty cbor checkpointing",
        query_embedding=(1.0, 0.0, 0.0),
        top_k=2,
        lexical_weight=0.1,
    )
    assert len(vector_hits) == 2
    assert vector_hits[0].passage.passage_id == "psg-b"


def test_hybrid_index_rejects_broken_provenance_and_uncontained_uri(tmp_path: Path) -> None:
    """INV-008: Upserts fail closed on missing artifacts, overflowing spans, or raw local paths."""
    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "cas_guard"))
    receipt = lake.put_blob(b"short-doc")
    index = LanceHybridIndex(
        ContainedPath.from_parts(tmp_path, "lance_guard"),
        artifact_lake=lake,
    )

    missing_sha = compute_sha256_hex(b"nonexistent-artifact")
    ghost_passage = IndexedPassage(
        passage_id="psg-ghost",
        corpus_namespace="research",
        text="ghost",
        provenance=ProvenanceSpan(
            artifact_uri=f"cas://sha256/{missing_sha}",
            artifact_sha256=missing_sha,
            start_byte=0,
            end_byte=5,
        ),
    )
    with pytest.raises(ValueError, match="missing"):
        index.upsert_passages((ghost_passage,))

    overflow_passage = IndexedPassage(
        passage_id="psg-overflow",
        corpus_namespace="research",
        text="overflow",
        provenance=ProvenanceSpan(
            artifact_uri=receipt.artifact_uri,
            artifact_sha256=receipt.sha256_hex,
            start_byte=0,
            end_byte=999,
        ),
    )
    with pytest.raises(ValueError, match="byte span"):
        index.upsert_passages((overflow_passage,))

    with pytest.raises(ValueError, match="s3://"):
        LanceHybridIndex("relative/uncontained/dir")
