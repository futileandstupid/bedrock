"""LanceDB local NVMe and ``s3://`` hybrid BM25 + vector retrieval adapter (INV-008, INV-014)."""

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Final, Protocol

import boto3
import lancedb
from jezz.guards import (
    BoundedText,
    ContainedPath,
    FiniteFloat,
    IdentifierStr,
    InstanceGuard,
    NonNegativeInt,
    ShortText,
    jezz_callable,
)
from pydantic import Field

from bedrock.domain import (
    ArtifactLakePort,
    BoundedBlobBytes,
    BoundedSearchTopK,
    EmbeddingVectorTuple,
    HybridSearchHit,
    IndexedPassage,
    ProvenanceSpan,
    is_valid_byte_span,
)

_MAX_INDEX_SCAN_ROWS: Final[int] = 50_000
_BM25_K1: Final[float] = 1.5
_BM25_B: Final[float] = 0.75
_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9_]+")
_S3_LANCE_URI_RE: Final[re.Pattern[str]] = re.compile(
    r"^s3://[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]/[A-Za-z0-9_./-]{1,512}$"
)


class FrozenAwsCredentialsProto(Protocol):
    """Structural frozen credential view returned by ``get_frozen_credentials()``."""

    @property
    def access_key(self) -> str | None: ...

    @property
    def secret_key(self) -> str | None: ...

    @property
    def token(self) -> str | None: ...


class AwsCredentialsResolverProto(Protocol):
    """Structural credential resolver view returned by ``boto3.Session.get_credentials()``."""

    def get_frozen_credentials(self) -> FrozenAwsCredentialsProto | None: ...


class Boto3SessionProto(Protocol):
    """Structural ``boto3.Session`` protocol supporting offline credential-chain testing."""

    @property
    def region_name(self) -> str | None: ...

    def get_credentials(self) -> AwsCredentialsResolverProto | None: ...


class _LanceMergeBuilderProto(Protocol):
    def when_matched_update_all(self) -> _LanceMergeBuilderProto: ...
    def when_not_matched_insert_all(self) -> _LanceMergeBuilderProto: ...
    def execute(self, new_data: Sequence[Mapping[str, object]]) -> object: ...


class _LanceQueryProto(Protocol):
    def limit(self, limit: int) -> _LanceQueryProto: ...
    def to_list(self) -> list[dict[str, object]]: ...


class _LanceTableProto(Protocol):
    def merge_insert(self, on: str) -> _LanceMergeBuilderProto: ...
    def search(self) -> _LanceQueryProto: ...


class _LanceConnectionProto(Protocol):
    def open_table(self, name: str) -> _LanceTableProto: ...
    def create_table(
        self,
        name: str,
        data: Sequence[Mapping[str, object]],
    ) -> _LanceTableProto: ...


@dataclass(frozen=True)
class _LanceIndexConfig:
    storage_uri: str
    table_name: str
    artifact_lake: ArtifactLakePort | None


def _resolve_lance_storage_uri(storage_target: ContainedPath | str) -> str:
    if isinstance(storage_target, ContainedPath):
        storage_target.resolved_path.mkdir(parents=True, exist_ok=True)
        return str(storage_target.resolved_path)
    cleaned = storage_target.strip()
    if ".." in cleaned or _S3_LANCE_URI_RE.fullmatch(cleaned) is None:
        msg = (
            f"Invalid LanceDB storage target '{cleaned}'; pass a ContainedPath for local NVMe "
            "directories or a canonical 's3://<bucket>/<prefix>' URI."
        )
        raise ValueError(msg)
    return cleaned


def _verify_provenance_against_lake(
    span: ProvenanceSpan,
    lake: ArtifactLakePort | None,
) -> None:
    if lake is None:
        return
    ref = lake.head_blob(span.artifact_sha256)
    if ref is None:
        msg = f"Provenance artifact '{span.artifact_sha256}' is missing from ArtifactLakePort."
        raise ValueError(msg)
    if not is_valid_byte_span(span.start_byte, span.end_byte, ref.size_bytes):
        msg = (
            f"ProvenanceSpan [{span.start_byte}, {span.end_byte}) exceeds artifact byte span "
            f"ceiling ({ref.size_bytes} bytes) for '{span.artifact_sha256}'."
        )
        raise ValueError(msg)


def _passage_to_lance_row(passage: IndexedPassage) -> dict[str, object]:
    vec = [float(x) for x in passage.embedding] if passage.embedding else [0.0]
    return {
        "row_key": f"{passage.corpus_namespace}::{passage.passage_id}",
        "passage_id": passage.passage_id,
        "corpus_namespace": passage.corpus_namespace,
        "text": passage.text,
        "artifact_uri": passage.provenance.artifact_uri,
        "artifact_sha256": passage.provenance.artifact_sha256,
        "start_byte": int(passage.provenance.start_byte),
        "end_byte": int(passage.provenance.end_byte),
        "embedding_dim": len(passage.embedding),
        "embedding": vec,
    }


def _lance_row_to_passage(row: Mapping[str, object]) -> IndexedPassage:
    raw_dim = row.get("embedding_dim", 0)
    dim = int(raw_dim) if isinstance(raw_dim, int | float | str) else 0
    raw_vec = row.get("embedding")
    embedding = (
        tuple(float(v) for v in raw_vec[:dim] if isinstance(v, int | float))
        if dim > 0 and isinstance(raw_vec, Sequence) and not isinstance(raw_vec, str | bytes)
        else ()
    )
    start_b = row.get("start_byte", 0)
    end_b = row.get("end_byte", 0)
    span = ProvenanceSpan(
        artifact_uri=str(row["artifact_uri"]),
        artifact_sha256=str(row["artifact_sha256"]),
        start_byte=int(start_b) if isinstance(start_b, int | float | str) else 0,
        end_byte=int(end_b) if isinstance(end_b, int | float | str) else 0,
    )
    return IndexedPassage(
        passage_id=str(row["passage_id"]),
        corpus_namespace=str(row["corpus_namespace"]),
        text=str(row["text"]),
        provenance=span,
        embedding=embedding,
    )


def _tokenize_terms(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _compute_bm25_scores(
    passages: Sequence[IndexedPassage],
    query_text: str,
) -> list[float]:
    query_terms = _tokenize_terms(query_text)
    if not passages or not query_terms:
        return [0.0 for _ in passages]
    doc_tokens = [_tokenize_terms(p.text) for p in passages]
    n_docs = len(doc_tokens)
    avg_dl = max(sum(len(toks) for toks in doc_tokens) / max(n_docs, 1), 1.0)
    term_Postings = [Counter(toks) for toks in doc_tokens]
    unique_q = tuple(dict.fromkeys(query_terms))
    df_by_term = {t: sum(1 for tf_map in term_Postings if tf_map[t] > 0) for t in unique_q}
    raw_scores: list[float] = []
    for toks, tf_map in zip(doc_tokens, term_Postings, strict=True):
        dl = len(toks)
        score = 0.0
        for term in unique_q:
            tf = tf_map[term]
            if tf <= 0:
                continue
            df = df_by_term[term]
            idf = math.log(1.0 + ((n_docs - df + 0.5) / (df + 0.5)))
            denom = tf + _BM25_K1 * (1.0 - _BM25_B + _BM25_B * (dl / avg_dl))
            if denom > 0.0:
                score += idf * ((tf * (_BM25_K1 + 1.0)) / denom)
        raw_scores.append(score)
    peak = max(raw_scores, default=0.0)
    return [s / peak if peak > 0.0 else 0.0 for s in raw_scores]


def _cosine_similarity_unit(
    vec_a: Sequence[float],
    vec_b: Sequence[float],
) -> float:
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    denom = norm_a * norm_b
    if denom <= 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / denom))


def _rank_hybrid_candidates(
    passages: Sequence[IndexedPassage],
    query_text: str,
    query_embedding: Sequence[float],
    lexical_weight: float,
    top_k: int,
) -> tuple[HybridSearchHit, ...]:
    bm25_scores = _compute_bm25_scores(passages, query_text)
    clamped_w = min(max(lexical_weight, 0.0), 1.0)
    has_vec_query = len(query_embedding) > 0
    hits: list[HybridSearchHit] = []
    for passage, lex in zip(passages, bm25_scores, strict=True):
        vec = _cosine_similarity_unit(query_embedding, passage.embedding) if has_vec_query else 0.0
        fused = (clamped_w * lex) + ((1.0 - clamped_w) * vec) if has_vec_query else lex
        hits.append(
            HybridSearchHit(
                passage=passage,
                lexical_score=lex,
                vector_score=vec,
                fused_score=fused,
            )
        )
    hits.sort(key=lambda h: (-h.fused_score, h.passage.passage_id))
    return tuple(hits[:top_k])


def _build_default_boto3_session(explicit_region: str) -> Boto3SessionProto:
    session: Boto3SessionProto = boto3.Session(region_name=explicit_region or None)
    return session


def _extract_frozen_credential_options(
    session: Boto3SessionProto,
) -> dict[IdentifierStr, ShortText]:
    creds = session.get_credentials()
    frozen = creds.get_frozen_credentials() if creds is not None else None
    if frozen is None:
        return {}
    access_key = (frozen.access_key or "").strip()
    secret_key = (frozen.secret_key or "").strip()
    if not (access_key and secret_key):
        return {}
    resolved: dict[IdentifierStr, ShortText] = {
        "aws_access_key_id": access_key,
        "aws_secret_access_key": secret_key,
    }
    session_token = (frozen.token or "").strip()
    if session_token:
        resolved["aws_session_token"] = session_token
    return resolved


@jezz_callable
def resolve_s3_storage_options(
    aws_region: BoundedText = "",
    *,
    session: Annotated[Boto3SessionProto, InstanceGuard(object)] | None = None,
) -> dict[IdentifierStr, ShortText]:
    """Resolve Arrow ``object_store`` S3 credentials and region via ``boto3.Session``."""
    explicit_region = aws_region.strip()
    active_session = (
        session if session is not None else _build_default_boto3_session(explicit_region)
    )
    options = _extract_frozen_credential_options(active_session)
    resolved_region = explicit_region or (active_session.region_name or "").strip()
    if resolved_region:
        options["aws_region"] = resolved_region
    return options


def _connect_lance_db(
    uri: str,
    *,
    is_s3_target: bool,
    storage_options: Mapping[IdentifierStr, ShortText] | None,
    aws_region: str,
) -> _LanceConnectionProto:
    if not is_s3_target:
        local_conn: _LanceConnectionProto = lancedb.connect(uri)
        return local_conn
    if storage_options is not None:
        explicit_conn: _LanceConnectionProto = lancedb.connect(
            uri,
            storage_options=dict(storage_options),
        )
        return explicit_conn
    resolved_options = resolve_s3_storage_options(aws_region=aws_region)
    if resolved_options:
        bridged_conn: _LanceConnectionProto = lancedb.connect(
            uri,
            storage_options=resolved_options,
        )
        return bridged_conn
    fallback_conn: _LanceConnectionProto = lancedb.connect(uri)
    return fallback_conn


class LanceHybridIndex:
    """Embedded LanceDB ``HybridIndexPort`` enforcing ``ProvenanceSpan`` closure (INV-008)."""

    @jezz_callable
    def __init__(
        self,
        storage_target: ContainedPath | ShortText,
        *,
        table_name: IdentifierStr = "passages",
        artifact_lake: Annotated[ArtifactLakePort, InstanceGuard(object)] | None = None,
        storage_options: (
            Annotated[Mapping[IdentifierStr, ShortText], Field(max_length=32)] | None
        ) = None,
        aws_region: BoundedText = "",
    ) -> None:
        """Connect LanceDB against a confined local NVMe ``ContainedPath`` or ``s3://`` URI."""
        uri = _resolve_lance_storage_uri(storage_target)
        is_s3 = not isinstance(storage_target, ContainedPath)
        self._cfg: _LanceIndexConfig = _LanceIndexConfig(
            storage_uri=uri,
            table_name=table_name,
            artifact_lake=artifact_lake,
        )
        self._db: _LanceConnectionProto = _connect_lance_db(
            uri,
            is_s3_target=is_s3,
            storage_options=storage_options,
            aws_region=aws_region,
        )

    def _open_existing_table(self) -> _LanceTableProto | None:
        try:
            return self._db.open_table(self._cfg.table_name)
        except ValueError, FileNotFoundError:
            return None

    @jezz_callable
    def upsert_passages(
        self,
        passages: Annotated[Sequence[IndexedPassage], Field(max_length=1000)],
    ) -> NonNegativeInt:
        """Validate ``ProvenanceSpan`` closure and upsert ``passages`` into LanceDB."""
        if not passages:
            return 0
        deduped_by_key: dict[str, dict[str, object]] = {}
        for passage in passages:
            _verify_provenance_against_lake(passage.provenance, self._cfg.artifact_lake)
            row = _passage_to_lance_row(passage)
            deduped_by_key[str(row["row_key"])] = row
        rows = list(deduped_by_key.values())
        existing = self._open_existing_table()
        if existing is None:
            self._db.create_table(self._cfg.table_name, data=rows)
            return len(passages)
        (
            existing.merge_insert("row_key")
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute(rows)
        )
        return len(passages)

    @jezz_callable
    def search_hybrid(
        self,
        corpus_namespace: IdentifierStr,
        query_text: ShortText,
        *,
        query_embedding: EmbeddingVectorTuple = (),
        top_k: BoundedSearchTopK = 10,
        lexical_weight: FiniteFloat = 0.5,
    ) -> tuple[HybridSearchHit, ...]:
        """Execute BM25 + vector similarity retrieval ordered descending by ``fused_score``."""
        table = self._open_existing_table()
        if table is None:
            return ()
        raw_rows = table.search().limit(_MAX_INDEX_SCAN_ROWS).to_list()
        candidates: list[IndexedPassage] = []
        for row in raw_rows:
            if str(row.get("corpus_namespace", "")) != corpus_namespace:
                continue
            passage = _lance_row_to_passage(row)
            _verify_provenance_against_lake(passage.provenance, self._cfg.artifact_lake)
            candidates.append(passage)
        if not candidates:
            return ()
        return _rank_hybrid_candidates(
            candidates,
            query_text,
            query_embedding,
            lexical_weight,
            top_k,
        )

    @jezz_callable
    def resolve_provenance_slice(self, span: ProvenanceSpan) -> BoundedBlobBytes:
        """Resolve and verify exact ``[start_byte, end_byte)`` bytes from ``ArtifactLakePort``."""
        lake = self._cfg.artifact_lake
        if lake is None:
            msg = "Cannot resolve ProvenanceSpan bytes without an attached ArtifactLakePort."
            raise ValueError(msg)
        blob = lake.get_blob(span.artifact_sha256)
        if not is_valid_byte_span(span.start_byte, span.end_byte, len(blob)):
            msg = (
                f"ProvenanceSpan [{span.start_byte}, {span.end_byte}) exceeds verified blob size "
                f"({len(blob)} bytes) for '{span.artifact_sha256}'."
            )
            raise ValueError(msg)
        return blob[span.start_byte : span.end_byte]
