"""LanceDB hybrid BM25 + vector ranking and provenance closure tests (INV-008)."""

import ast
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import boto3
import lancedb
import pytest
from jezz.guards import ContainedPath, read_bounded_text

from bedrock.domain import (
    HybridIndexPort,
    IndexedPassage,
    ProvenanceSpan,
    compute_sha256_hex,
)
from bedrock.index import (
    AwsCredentialsResolverProto,
    Boto3SessionProto,
    FrozenAwsCredentialsProto,
    LanceHybridIndex,
    resolve_s3_storage_options,
)
from bedrock.local import LocalCasArtifactLake


@dataclass(frozen=True)
class _FakeFrozenCreds:
    access_key: str | None = None
    secret_key: str | None = None
    token: str | None = None


@dataclass(frozen=True)
class _FakeCredsResolver:
    frozen: FrozenAwsCredentialsProto | None = None

    def get_frozen_credentials(self) -> FrozenAwsCredentialsProto | None:
        return self.frozen


@dataclass(frozen=True)
class _FakeBoto3Session:
    region_name: str | None = None
    creds: AwsCredentialsResolverProto | None = None

    def get_credentials(self) -> AwsCredentialsResolverProto | None:
        return self.creds


@dataclass
class _ConnectSpy:
    connect_calls: list[tuple[str, dict[str, str] | None]] = field(default_factory=list)
    session_regions: list[str | None] = field(default_factory=list)


@dataclass(frozen=True)
class _EmptyS3LanceConn:
    """Offline LanceDB connection fake raising ``FileNotFoundError`` for unopened tables."""

    uri: str

    def open_table(self, name: str) -> object:
        raise FileNotFoundError(f"{self.uri}:{name}")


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


def test_resolve_s3_storage_options_and_lance_s3_bridging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-014: resolve_s3_storage_options bridges frozen boto3 credentials into s3:// LanceDB."""
    sts_session: Boto3SessionProto = _FakeBoto3Session(
        region_name="us-west-2",
        creds=_FakeCredsResolver(
            _FakeFrozenCreds(
                access_key="test-access-id",
                secret_key="test-secret-val",
                token="test-session-tok",
            )
        ),
    )
    assert resolve_s3_storage_options(session=sts_session) == {
        "aws_access_key_id": "test-access-id",
        "aws_secret_access_key": "test-secret-val",
        "aws_session_token": "test-session-tok",
        "aws_region": "us-west-2",
    }
    assert resolve_s3_storage_options(" eu-central-1 ", session=sts_session)["aws_region"] == (
        "eu-central-1"
    )

    static_session: Boto3SessionProto = _FakeBoto3Session(
        region_name=None,
        creds=_FakeCredsResolver(
            _FakeFrozenCreds(access_key="static-id", secret_key="static-secret", token="")
        ),
    )
    assert resolve_s3_storage_options(session=static_session) == {
        "aws_access_key_id": "static-id",
        "aws_secret_access_key": "static-secret",
    }
    assert resolve_s3_storage_options(session=_FakeBoto3Session()) == {}
    assert (
        resolve_s3_storage_options(
            session=_FakeBoto3Session(creds=_FakeCredsResolver(_FakeFrozenCreds(access_key="only")))
        )
        == {}
    )

    spy = _ConnectSpy()

    def _fake_session(*, region_name: str | None = None) -> Boto3SessionProto:
        spy.session_regions.append(region_name)
        return sts_session

    def _fake_connect(
        uri: str,
        *,
        storage_options: Mapping[str, str] | None = None,
    ) -> _EmptyS3LanceConn:
        copied = dict(storage_options) if storage_options is not None else None
        spy.connect_calls.append((uri, copied))
        return _EmptyS3LanceConn(uri)

    monkeypatch.setattr(boto3, "Session", _fake_session)
    monkeypatch.setattr(lancedb, "connect", _fake_connect)

    s3_idx = LanceHybridIndex("s3://futile-bedrock-lake/lancedb", aws_region="us-east-1")
    assert s3_idx.search_hybrid("research", "probe") == ()
    assert spy.session_regions == ["us-east-1"]
    assert spy.connect_calls == [
        (
            "s3://futile-bedrock-lake/lancedb",
            {
                "aws_access_key_id": "test-access-id",
                "aws_secret_access_key": "test-secret-val",
                "aws_session_token": "test-session-tok",
                "aws_region": "us-east-1",
            },
        )
    ]


def test_lance_s3_overrides_fallbacks_and_local_no_boto(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-014: Explicit storage_options, empty fallback, local no-boto, and zero aws imports."""
    spy = _ConnectSpy()

    def _fake_empty_session(*, region_name: str | None = None) -> Boto3SessionProto:
        spy.session_regions.append(region_name)
        return _FakeBoto3Session()

    def _fake_connect(
        uri: str,
        *,
        storage_options: Mapping[str, str] | None = None,
    ) -> _EmptyS3LanceConn:
        copied = dict(storage_options) if storage_options is not None else None
        spy.connect_calls.append((uri, copied))
        return _EmptyS3LanceConn(uri)

    monkeypatch.setattr(boto3, "Session", _fake_empty_session)
    monkeypatch.setattr(lancedb, "connect", _fake_connect)

    explicit_opts = {
        "aws_region": "ap-northeast-1",
        "aws_access_key_id": "explicit-id",
        "aws_secret_access_key": "explicit-secret",
    }
    LanceHybridIndex("s3://futile-bedrock-lake/explicit", storage_options=explicit_opts)
    assert spy.session_regions == []
    assert spy.connect_calls[0] == ("s3://futile-bedrock-lake/explicit", explicit_opts)

    LanceHybridIndex("s3://futile-bedrock-lake/fallback")
    assert spy.session_regions == [None]
    assert spy.connect_calls[1] == ("s3://futile-bedrock-lake/fallback", None)

    local_cp = ContainedPath.from_parts(tmp_path, "local_nvme_no_boto")
    LanceHybridIndex(local_cp, aws_region="us-east-1")
    assert spy.session_regions == [None]
    assert spy.connect_calls[2] == (str(local_cp.resolved_path), None)

    repo_root = Path(__file__).resolve().parents[1]
    for rel in ("src/bedrock/index/lance_store.py", "src/bedrock/index/__init__.py"):
        tree = ast.parse(read_bounded_text(ContainedPath.from_parts(repo_root, rel)), filename=rel)
        imported = [
            node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
        ] + [
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        ]
        assert not any(mod == "bedrock.aws" or mod.startswith("bedrock.aws.") for mod in imported)
