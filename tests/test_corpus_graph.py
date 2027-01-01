"""Unit, immutability, CAS, and Hypothesis local-vs-AWS parity tests for ``CorpusGraphPort``."""

import ast
import io
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from jezz.guards import ContainedPath, read_bounded_text
from pydantic import ValidationError

from bedrock.aws import (
    AwsDynamoS3CorpusGraph,
    DynamoAttrValue,
    DynamoGetItemEnvelope,
    DynamoOperationalStateStore,
    DynamoQueryEnvelope,
    S3ArtifactLake,
    S3GetObjectEnvelope,
    S3HeadObjectEnvelope,
)
from bedrock.domain import (
    CorpusGraphPort,
    GraphEdgeRecord,
    GraphTraversalDirection,
    GraphVertexRecord,
    GraphVertexSearchHit,
    ProvenanceSpan,
    StoredDocumentSubgraph,
    compute_sha256_hex,
)
from bedrock.domain.schemas import CasConflictError
from bedrock.local import LocalCasArtifactLake, LocalSqliteCorpusGraph, LocalSqliteStateStore


class _GraphAwsClientError(Exception):
    """Structured AWS ClientError fake carrying an Error.Code dictionary."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.response: dict[str, dict[str, str]] = {"Error": {"Code": code, "Message": message}}


class _HermeticS3Client:
    """In-memory S3 client fake backing ``S3ArtifactLake`` for graph parity tests."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], tuple[bytes, str, str, dict[str, str]]] = {}

    def put_object(self, **kwargs: object) -> Mapping[str, str]:
        bucket = str(kwargs["Bucket"])
        key = str(kwargs["Key"])
        raw_body = kwargs["Body"]
        body = raw_body if isinstance(raw_body, bytes) else bytes(str(raw_body), "utf-8")
        ctype = str(kwargs.get("ContentType", "application/octet-stream"))
        chk = str(kwargs.get("ChecksumSHA256", ""))
        raw_meta = kwargs.get("Metadata")
        meta = (
            {str(k): str(v) for k, v in raw_meta.items()} if isinstance(raw_meta, Mapping) else {}
        )
        self.objects[(bucket, key)] = (body, ctype, chk, meta)
        return {"ChecksumSHA256": chk}

    def get_object(self, *, Bucket: str, Key: str) -> S3GetObjectEnvelope:
        entry = self.objects.get((Bucket, Key))
        if entry is None:
            raise _GraphAwsClientError("NoSuchKey", f"Missing S3 key '{Key}'.")
        body, ctype, chk, meta = entry
        return {
            "Body": io.BytesIO(body),
            "ContentLength": len(body),
            "ContentType": ctype,
            "ChecksumSHA256": chk,
            "Metadata": meta,
        }

    def head_object(self, *, Bucket: str, Key: str) -> S3HeadObjectEnvelope:
        entry = self.objects.get((Bucket, Key))
        if entry is None:
            raise _GraphAwsClientError("404", f"Missing S3 key '{Key}'.")
        body, ctype, chk, meta = entry
        return {
            "ContentLength": len(body),
            "ContentType": ctype,
            "ChecksumSHA256": chk,
            "Metadata": meta,
        }


class _HermeticDynamoClient:
    """In-memory single-table DynamoDB fake with get_item, put_item, and query (zero Scan)."""

    def __init__(self) -> None:
        self.items: dict[tuple[str, str, str], dict[str, DynamoAttrValue]] = {}

    def get_item(
        self,
        *,
        TableName: str,
        Key: Mapping[str, DynamoAttrValue],
        ConsistentRead: bool = True,
    ) -> DynamoGetItemEnvelope:
        _ = ConsistentRead
        pk = str(Key["pk"].get("S", ""))
        sk = str(Key["sk"].get("S", ""))
        found = self.items.get((TableName, pk, sk))
        return {"Item": found} if found is not None else {}

    def put_item(
        self,
        *,
        TableName: str,
        Item: Mapping[str, DynamoAttrValue],
        ConditionExpression: str,
        ExpressionAttributeNames: Mapping[str, str] | None = None,
        ExpressionAttributeValues: Mapping[str, DynamoAttrValue] | None = None,
    ) -> Mapping[str, str]:
        _ = ExpressionAttributeNames
        pk = str(Item["pk"].get("S", ""))
        sk = str(Item["sk"].get("S", ""))
        existing = self.items.get((TableName, pk, sk))
        if "attribute_not_exists" in ConditionExpression:
            if existing is not None:
                raise _GraphAwsClientError("ConditionalCheckFailedException", "Item exists.")
            self.items[(TableName, pk, sk)] = dict(Item)
            return {"Status": "OK"}
        exp_n = (
            ExpressionAttributeValues[":expected_ver"].get("N", "")
            if ExpressionAttributeValues is not None
            else ""
        )
        if existing is None or existing.get("version", {}).get("N", "") != exp_n:
            raise _GraphAwsClientError("ConditionalCheckFailedException", "Version mismatch.")
        self.items[(TableName, pk, sk)] = dict(Item)
        return {"Status": "OK"}

    def query(
        self,
        *,
        TableName: str,
        KeyConditionExpression: str,
        ExpressionAttributeValues: Mapping[str, DynamoAttrValue],
        ScanIndexForward: bool = True,
        Limit: int = 100,
    ) -> DynamoQueryEnvelope:
        _ = KeyConditionExpression
        pk_val = str(ExpressionAttributeValues[":pk"].get("S", ""))
        sk_prefix = str(ExpressionAttributeValues[":sk_prefix"].get("S", ""))
        matched = [
            item
            for (tbl, pk, sk), item in self.items.items()
            if tbl == TableName and pk == pk_val and sk.startswith(sk_prefix)
        ]
        matched.sort(key=lambda row: str(row["sk"].get("S", "")), reverse=not ScanIndexForward)
        return {"Items": matched[:Limit]}


@dataclass(frozen=True)
class _DualGraphHarness:
    local_lake: LocalCasArtifactLake
    local_state: LocalSqliteStateStore
    local_graph: LocalSqliteCorpusGraph
    aws_lake: S3ArtifactLake
    aws_state: DynamoOperationalStateStore
    aws_graph: AwsDynamoS3CorpusGraph
    dynamo_client: _HermeticDynamoClient


def _build_dual_harness(root: Path) -> _DualGraphHarness:
    local_lake = LocalCasArtifactLake(ContainedPath.from_parts(root, "cas"))
    db_cp = ContainedPath.from_parts(root, "bedrock.sqlite3")
    local_state = LocalSqliteStateStore(db_cp)
    local_graph = LocalSqliteCorpusGraph(db_cp, local_lake)
    s3_client = _HermeticS3Client()
    dyn_client = _HermeticDynamoClient()
    aws_lake = S3ArtifactLake("futile-bedrock-graph-test", key_prefix="v2", client=s3_client)
    aws_state = DynamoOperationalStateStore("futile_bedrock_single_tbl", client=dyn_client)
    aws_graph = AwsDynamoS3CorpusGraph("futile_bedrock_single_tbl", aws_lake, client=dyn_client)
    return _DualGraphHarness(
        local_lake=local_lake,
        local_state=local_state,
        local_graph=local_graph,
        aws_lake=aws_lake,
        aws_state=aws_state,
        aws_graph=aws_graph,
        dynamo_client=dyn_client,
    )


def _doc_vertex(
    ns: str,
    doc_sha: str,
    node_id: str,
    kind: str,
    subtype: str,
    xkeys: tuple[str, ...] = (),
) -> GraphVertexRecord:
    span = ProvenanceSpan(
        artifact_uri=f"cas://sha256/{doc_sha}",
        artifact_sha256=doc_sha,
        start_byte=0,
        end_byte=12,
    )
    return GraphVertexRecord(
        node_id=node_id,
        graph_namespace=ns,
        doc_sha256=doc_sha,
        node_kind=kind,
        node_subtype=subtype,
        canonical_label=f"Label {node_id}",
        external_keys=xkeys,
        provenance_spans=(span,),
    )


def test_graph_domain_schemas_and_rank1_boundary() -> None:
    """INV-BDK-GRAPH-001/002: Validate vertex/subgraph invariants and rank-1 import isolation."""
    doc_sha = compute_sha256_hex(b"primary-document-payload")
    v_ok = _doc_vertex("research", doc_sha, "v-1", "entity", "org", (" doi:10.1/abc ", "ein:12-3"))
    assert v_ok.external_keys == ("doi:10.1/abc", "ein:12-3")
    hit = GraphVertexSearchHit(vertex=v_ok, lexical_score=0.9, vector_score=0.5, fused_score=0.7)
    assert hit.vertex.node_id == "v-1"

    with pytest.raises(ValidationError):
        GraphVertexRecord(
            node_id="v-bad-empty-span",
            graph_namespace="research",
            doc_sha256=doc_sha,
            node_kind="entity",
            node_subtype="org",
            canonical_label="Bad",
            provenance_spans=(
                ProvenanceSpan(
                    artifact_uri=f"cas://sha256/{doc_sha}",
                    artifact_sha256=doc_sha,
                    start_byte=4,
                    end_byte=4,
                ),
            ),
        )
    with pytest.raises(ValidationError):
        GraphVertexRecord(
            node_id="v-missing-spans",
            graph_namespace="research",
            doc_sha256=doc_sha,
            node_kind="entity",
            node_subtype="org",
            canonical_label="Missing Spans",
        )
    other_sha = compute_sha256_hex(b"other-document")
    with pytest.raises(ValidationError):
        GraphVertexRecord(
            node_id="v-wrong-sha",
            graph_namespace="research",
            doc_sha256=doc_sha,
            node_kind="entity",
            node_subtype="org",
            canonical_label="Wrong Sha",
            provenance_spans=(
                ProvenanceSpan(
                    artifact_uri=f"cas://sha256/{other_sha}",
                    artifact_sha256=other_sha,
                    start_byte=0,
                    end_byte=4,
                ),
            ),
        )
    with pytest.raises(ValidationError):
        _doc_vertex("research", doc_sha, "v-blank-key", "entity", "org", ("   ",))
    with pytest.raises(ValidationError):
        _doc_vertex("research", doc_sha, "v-dup-key", "entity", "org", ("doi:1", " doi:1 "))


def test_subgraph_closure_and_zero_upward_imports() -> None:
    """INV-BDK-GRAPH-001/002: Reject broken StoredDocumentSubgraph closures and upward imports."""
    doc_sha = compute_sha256_hex(b"subgraph-closure-bytes")
    v1 = _doc_vertex("ns1", doc_sha, "n1", "entity", "person")
    v2 = _doc_vertex("ns1", doc_sha, "n2", "entity", "org")
    with pytest.raises(ValidationError):
        StoredDocumentSubgraph(graph_namespace="ns1", doc_sha256=doc_sha, vertices=(v1, v1))
    with pytest.raises(ValidationError):
        StoredDocumentSubgraph(graph_namespace="ns2", doc_sha256=doc_sha, vertices=(v1,))
    dangling = GraphEdgeRecord(
        edge_id="e-dangling",
        graph_namespace="ns1",
        source_id="n1",
        target_id="n-missing",
        edge_kind="affiliated_with",
        doc_sha256=doc_sha,
    )
    with pytest.raises(ValidationError):
        StoredDocumentSubgraph(
            graph_namespace="ns1",
            doc_sha256=doc_sha,
            vertices=(v1, v2),
            edges=(dangling,),
        )
    e_ok = GraphEdgeRecord(
        edge_id="e-1",
        graph_namespace="ns1",
        source_id="n1",
        target_id="n2",
        edge_kind="affiliated_with",
        doc_sha256=doc_sha,
    )
    with pytest.raises(ValidationError):
        StoredDocumentSubgraph(
            graph_namespace="ns1",
            doc_sha256=doc_sha,
            vertices=(v1, v2),
            edges=(e_ok, e_ok),
        )

    forbidden = {"alloy", "augur", "conduit", "meridian"}
    repo_root = Path(__file__).resolve().parents[1]
    for rel in (
        "src/bedrock/domain/graph.py",
        "src/bedrock/local/graph_store.py",
        "src/bedrock/aws/graph_store.py",
    ):
        tree = ast.parse(read_bounded_text(ContainedPath.from_parts(repo_root, rel)), filename=rel)
        roots = {
            (n.module or "").split(".", maxsplit=1)[0]
            for n in ast.walk(tree)
            if isinstance(n, ast.ImportFrom)
        } | {
            a.name.split(".", maxsplit=1)[0]
            for n in ast.walk(tree)
            if isinstance(n, ast.Import)
            for a in n.names
        }
        assert not (roots & forbidden)


def _seed_two_documents(h: _DualGraphHarness) -> tuple[str, str, StoredDocumentSubgraph]:
    doc1_bytes = b"document-one-verified-bytes-payload"
    doc2_bytes = b"document-two-verified-bytes-payload"
    r1_loc = h.local_lake.put_blob(doc1_bytes)
    r1_aws = h.aws_lake.put_blob(doc1_bytes)
    assert r1_loc.sha256_hex == r1_aws.sha256_hex
    r2_loc = h.local_lake.put_blob(doc2_bytes)
    h.aws_lake.put_blob(doc2_bytes)

    d1 = r1_loc.sha256_hex
    d2 = r2_loc.sha256_hex
    sub1 = StoredDocumentSubgraph(
        graph_namespace="corpus_a",
        doc_sha256=d1,
        vertices=(
            _doc_vertex("corpus_a", d1, "v-b", "entity", "org", ("ein:99-1", "rfc:9110")),
            _doc_vertex("corpus_a", d1, "v-a", "entity", "person", ("orcid:0001",)),
            _doc_vertex("corpus_a", d1, "v-c", "claim", "finding"),
        ),
        edges=(
            GraphEdgeRecord(
                edge_id="e-2",
                graph_namespace="corpus_a",
                source_id="v-a",
                target_id="v-b",
                edge_kind="works_at",
                edge_role="author",
                doc_sha256=d1,
            ),
            GraphEdgeRecord(
                edge_id="e-1",
                graph_namespace="corpus_a",
                source_id="v-a",
                target_id="v-c",
                edge_kind="asserts",
                doc_sha256=d1,
            ),
        ),
    )
    sub2 = StoredDocumentSubgraph(
        graph_namespace="corpus_a",
        doc_sha256=d2,
        vertices=(_doc_vertex("corpus_a", d2, "v-d", "entity", "org", ("ein:99-1",)),),
    )
    rcpt_loc = h.local_graph.put_document_subgraph(sub1)
    rcpt_aws = h.aws_graph.put_document_subgraph(sub1)
    assert rcpt_loc.sha256_hex == rcpt_aws.sha256_hex and rcpt_loc.deduplicated is False
    assert h.local_graph.put_document_subgraph(sub1).deduplicated is True
    assert h.aws_graph.put_document_subgraph(sub1).deduplicated is True
    h.local_graph.put_document_subgraph(sub2)
    h.aws_graph.put_document_subgraph(sub2)
    return d1, d2, sub1


def test_local_and_aws_corpus_graph_parity_and_immutability(tmp_path: Path) -> None:
    """INV-BDK-GRAPH-002/003: Local SQLite and AWS Dynamo/S3 match 1-to-1 and enforce G_d locks."""
    h = _build_dual_harness(tmp_path)
    assert isinstance(h.local_graph, CorpusGraphPort)
    assert isinstance(h.aws_graph, CorpusGraphPort)
    assert h.aws_graph.timeout_sec == 15

    h.local_state.put_state_cas(
        "corpus_a", "cursor", b"v1", expected_version=0, updated_at_epoch_ms=1
    )
    h.aws_state.put_state_cas(
        "corpus_a", "cursor", b"v1", expected_version=0, updated_at_epoch_ms=1
    )

    d1, _d2, sub1 = _seed_two_documents(h)
    assert h.local_graph.get_document_subgraph("corpus_a", d1) == sub1
    assert h.aws_graph.get_document_subgraph("corpus_a", d1) == sub1
    missing_sha = compute_sha256_hex(b"never-sealed")
    assert h.local_graph.get_document_subgraph("corpus_a", missing_sha) is None
    assert h.aws_graph.get_document_subgraph("corpus_a", missing_sha) is None

    assert h.local_graph.get_vertex("corpus_a", "v-a") == h.aws_graph.get_vertex("corpus_a", "v-a")
    assert h.local_graph.get_vertex("corpus_a", "v-none") is None
    assert h.aws_graph.get_vertex("corpus_a", "v-none") is None

    kinds_loc = h.local_graph.query_vertices_by_kind("corpus_a", "entity")
    kinds_aws = h.aws_graph.query_vertices_by_kind("corpus_a", "entity")
    assert kinds_loc == kinds_aws
    assert tuple(v.node_id for v in kinds_loc) == ("v-a", "v-b", "v-d")
    assert h.local_graph.query_vertices_by_kind(
        "corpus_a", "entity", node_subtype="org"
    ) == h.aws_graph.query_vertices_by_kind("corpus_a", "entity", node_subtype="org")
    assert h.local_graph.query_vertices_by_kind(
        "corpus_a", "entity", limit=2
    ) == h.aws_graph.query_vertices_by_kind("corpus_a", "entity", limit=2)
    assert h.local_graph.query_vertices_by_external_key(
        "corpus_a", "ein:99-1"
    ) == h.aws_graph.query_vertices_by_external_key("corpus_a", "ein:99-1")
    assert tuple(
        v.node_id for v in h.local_graph.query_vertices_by_external_key("corpus_a", "ein:99-1")
    ) == ("v-b", "v-d")
    assert h.local_graph.query_edges("corpus_a", "v-a") == h.aws_graph.query_edges(
        "corpus_a", "v-a"
    )
    assert tuple(e.edge_id for e in h.local_graph.query_edges("corpus_a", "v-a")) == ("e-1", "e-2")
    assert h.local_graph.query_edges(
        "corpus_a",
        "v-b",
        direction=GraphTraversalDirection.INBOUND,
        edge_kind="works_at",
    ) == h.aws_graph.query_edges(
        "corpus_a",
        "v-b",
        direction=GraphTraversalDirection.INBOUND,
        edge_kind="works_at",
    )

    conflicting = StoredDocumentSubgraph(
        graph_namespace="corpus_a",
        doc_sha256=d1,
        vertices=(_doc_vertex("corpus_a", d1, "v-tampered", "entity", "org"),),
    )
    for store in (h.local_graph, h.aws_graph):
        with pytest.raises(ValueError, match="sealed"):
            store.put_document_subgraph(conflicting)
    assert h.local_state.get_state("corpus_a", "cursor") == h.aws_state.get_state(
        "corpus_a", "cursor"
    )


def test_overlay_cas_and_immutability_guards(tmp_path: Path) -> None:
    """INV-BDK-GRAPH-002: Overlay CAS enforces version monotonicity and forbids G_d mutation."""
    h = _build_dual_harness(tmp_path)
    d1, _d2, _sub1 = _seed_two_documents(h)
    assert h.local_graph.get_overlay_version("corpus_a") == 0
    assert h.aws_graph.get_overlay_version("corpus_a") == 0

    ov_v1 = GraphVertexRecord(
        node_id="ov-entity-1",
        graph_namespace="corpus_a",
        doc_sha256=None,
        node_kind="entity",
        node_subtype="canonical_org",
        canonical_label="Canonical Org 1",
        external_keys=("ein:99-1",),
    )
    ov_e1 = GraphEdgeRecord(
        edge_id="ov-edge-1",
        graph_namespace="corpus_a",
        source_id="ov-entity-1",
        target_id="v-b",
        edge_kind="resolves_mention",
        doc_sha256=None,
    )
    for store in (h.local_graph, h.aws_graph):
        with pytest.raises(CasConflictError):
            store.upsert_overlay_batch_cas(
                "corpus_a",
                (ov_v1,),
                (ov_e1,),
                expected_version=1,
                updated_at_epoch_ms=100,
            )

    gd_overwrite = GraphVertexRecord(
        node_id="v-a",
        graph_namespace="corpus_a",
        doc_sha256=None,
        node_kind="entity",
        node_subtype="hijack",
        canonical_label="Hijacked",
    )
    for store in (h.local_graph, h.aws_graph):
        with pytest.raises(ValueError, match="immutable"):
            store.upsert_overlay_batch_cas(
                "corpus_a",
                (gd_overwrite,),
                (),
                expected_version=0,
                updated_at_epoch_ms=110,
            )
        assert store.get_overlay_version("corpus_a") == 0

    non_overlay = _doc_vertex("corpus_a", d1, "ov-bad-doc", "entity", "org")
    for store in (h.local_graph, h.aws_graph):
        with pytest.raises(ValueError, match="doc_sha256"):
            store.upsert_overlay_batch_cas(
                "corpus_a",
                (non_overlay,),
                (),
                expected_version=0,
                updated_at_epoch_ms=120,
            )

    assert (
        h.local_graph.upsert_overlay_batch_cas(
            "corpus_a", (ov_v1,), (ov_e1,), expected_version=0, updated_at_epoch_ms=200
        )
        == 1
    )
    assert (
        h.aws_graph.upsert_overlay_batch_cas(
            "corpus_a", (ov_v1,), (ov_e1,), expected_version=0, updated_at_epoch_ms=200
        )
        == 1
    )
    for store in (h.local_graph, h.aws_graph):
        with pytest.raises(CasConflictError):
            store.upsert_overlay_batch_cas(
                "corpus_a", (), (), expected_version=0, updated_at_epoch_ms=210
            )

    ov_v1_updated = ov_v1.model_copy(
        update={
            "node_subtype": "merged_org",
            "canonical_label": "Canonical Org 1 Updated",
            "external_keys": ("lei:549300",),
        }
    )
    assert (
        h.local_graph.upsert_overlay_batch_cas(
            "corpus_a", (ov_v1_updated,), (), expected_version=1, updated_at_epoch_ms=300
        )
        == 2
    )
    assert (
        h.aws_graph.upsert_overlay_batch_cas(
            "corpus_a", (ov_v1_updated,), (), expected_version=1, updated_at_epoch_ms=300
        )
        == 2
    )
    assert h.local_graph.query_vertices_by_external_key(
        "corpus_a", "ein:99-1"
    ) == h.aws_graph.query_vertices_by_external_key("corpus_a", "ein:99-1")
    assert h.local_graph.query_vertices_by_external_key(
        "corpus_a", "lei:549300"
    ) == h.aws_graph.query_vertices_by_external_key("corpus_a", "lei:549300")
    assert (
        h.local_graph.query_vertices_by_kind("corpus_a", "entity", node_subtype="canonical_org")
        == h.aws_graph.query_vertices_by_kind("corpus_a", "entity", node_subtype="canonical_org")
        == ()
    )


def test_overflowing_provenance_span_rejected_against_lake(tmp_path: Path) -> None:
    """put_document_subgraph rejects ProvenanceSpan end_byte exceeding lake head_blob size."""
    h = _build_dual_harness(tmp_path)
    short_bytes = b"tiny"
    rcpt = h.local_lake.put_blob(short_bytes)
    h.aws_lake.put_blob(short_bytes)
    bad_vertex = GraphVertexRecord(
        node_id="v-overflow",
        graph_namespace="ns_guard",
        doc_sha256=rcpt.sha256_hex,
        node_kind="entity",
        node_subtype="org",
        canonical_label="Overflow",
        provenance_spans=(
            ProvenanceSpan(
                artifact_uri=rcpt.artifact_uri,
                artifact_sha256=rcpt.sha256_hex,
                start_byte=0,
                end_byte=50,
            ),
        ),
    )
    bad_sub = StoredDocumentSubgraph(
        graph_namespace="ns_guard",
        doc_sha256=rcpt.sha256_hex,
        vertices=(bad_vertex,),
    )
    for store in (h.local_graph, h.aws_graph):
        with pytest.raises(ValueError, match="byte"):
            store.put_document_subgraph(bad_sub)


def test_overlay_batch_validation_and_stratum_edge_guards(tmp_path: Path) -> None:
    """Cover foreign-doc collisions, G_d edge overwrite blocks, and overlay batch validators."""
    h = _build_dual_harness(tmp_path)
    d1, _d2, _sub1 = _seed_two_documents(h)
    unarchived_sha = compute_sha256_hex(b"unarchived-doc-bytes")
    unarchived_sub = StoredDocumentSubgraph(
        graph_namespace="corpus_a",
        doc_sha256=unarchived_sha,
        vertices=(_doc_vertex("corpus_a", unarchived_sha, "v-unarch", "entity", "org"),),
    )
    assert h.local_graph.put_document_subgraph(unarchived_sub).sha256_hex == (
        h.aws_graph.put_document_subgraph(unarchived_sub).sha256_hex
    )
    assert h.local_graph.query_vertices_by_external_key("corpus_a", "   ") == ()
    assert h.aws_graph.query_vertices_by_external_key("corpus_a", "   ") == ()

    collision_sha = compute_sha256_hex(b"foreign-doc-collision")
    dup_vtx_sub = StoredDocumentSubgraph(
        graph_namespace="corpus_a",
        doc_sha256=collision_sha,
        vertices=(_doc_vertex("corpus_a", collision_sha, "v-a", "entity", "person"),),
    )
    dup_edge_sub = StoredDocumentSubgraph(
        graph_namespace="corpus_a",
        doc_sha256=collision_sha,
        vertices=(
            _doc_vertex("corpus_a", collision_sha, "v-x1", "entity", "person"),
            _doc_vertex("corpus_a", collision_sha, "v-x2", "entity", "person"),
        ),
        edges=(
            GraphEdgeRecord(
                edge_id="e-1",
                graph_namespace="corpus_a",
                source_id="v-x1",
                target_id="v-x2",
                edge_kind="asserts",
                doc_sha256=collision_sha,
            ),
        ),
    )
    ov_v = GraphVertexRecord(
        node_id="ov-ok",
        graph_namespace="corpus_a",
        node_kind="entity",
        node_subtype="org",
        canonical_label="OK",
    )
    gd_edge_hijack = GraphEdgeRecord(
        edge_id="e-1",
        graph_namespace="corpus_a",
        source_id="ov-ok",
        target_id="v-a",
        edge_kind="hijack",
    )
    bad_batches = (
        ((ov_v.model_copy(update={"graph_namespace": "wrong_ns"}),), ()),
        ((ov_v, ov_v), ()),
        ((), (gd_edge_hijack.model_copy(update={"graph_namespace": "wrong_ns"}),)),
        ((), (gd_edge_hijack.model_copy(update={"doc_sha256": d1}),)),
        ((), (gd_edge_hijack.model_copy(update={"edge_id": "ov-dup"}),) * 2),
        ((), (gd_edge_hijack,)),
    )
    for store in (h.local_graph, h.aws_graph):
        with pytest.raises(ValueError, match="stratum"):
            store.put_document_subgraph(dup_vtx_sub)
        with pytest.raises(ValueError, match="stratum"):
            store.put_document_subgraph(dup_edge_sub)
        for v_batch, e_batch in bad_batches:
            with pytest.raises(ValueError):
                store.upsert_overlay_batch_cas(
                    "corpus_a",
                    v_batch,
                    e_batch,
                    expected_version=0,
                    updated_at_epoch_ms=50,
                )


_IDENT_CHARS = st.characters(whitelist_categories=("Ll", "Nd"), whitelist_characters="_-#%:")
_SAFE_TOKEN_ST = st.text(alphabet=_IDENT_CHARS, min_size=1, max_size=14).filter(
    lambda s: bool(s.strip()) and s == s.strip()
)


@dataclass(frozen=True)
class _PropDocSpec:
    suffix: str
    kinds: tuple[tuple[str, str, str], ...]
    include_edge: bool


_PROP_DOC_ST = st.builds(
    _PropDocSpec,
    suffix=_SAFE_TOKEN_ST,
    kinds=st.lists(
        st.tuples(
            st.sampled_from(("entity", "claim", "metric")),
            st.sampled_from(("org", "sub#1", "rate%a")),
            st.sampled_from(("doi:10.1/a#1", "ein:11-2", "rfc:9110")),
        ),
        min_size=1,
        max_size=4,
    ).map(tuple),
    include_edge=st.booleans(),
)


def _apply_prop_docs_and_overlay(
    h: _DualGraphHarness,
    ns: str,
    docs: list[_PropDocSpec],
    overlay_labels: list[str],
) -> list[str]:
    doc_shas: list[str] = []
    for d_idx, spec in enumerate(docs):
        raw = f"doc-{d_idx}-{spec.suffix}-content-payload".encode()
        sha = h.local_lake.put_blob(raw).sha256_hex
        h.aws_lake.put_blob(raw)
        doc_shas.append(sha)
        verts = tuple(
            GraphVertexRecord(
                node_id=f"d{d_idx}-v{v_idx}-{spec.suffix}",
                graph_namespace=ns,
                doc_sha256=sha,
                node_kind=kind,
                node_subtype=sub,
                canonical_label=f"L-{d_idx}-{v_idx}",
                external_keys=(xkey,),
                provenance_spans=(
                    ProvenanceSpan(
                        artifact_uri=f"cas://sha256/{sha}",
                        artifact_sha256=sha,
                        start_byte=0,
                        end_byte=len(raw),
                    ),
                ),
            )
            for v_idx, (kind, sub, xkey) in enumerate(spec.kinds)
        )
        edges = (
            (
                GraphEdgeRecord(
                    edge_id=f"d{d_idx}-e0-{spec.suffix}",
                    graph_namespace=ns,
                    source_id=verts[0].node_id,
                    target_id=verts[-1].node_id,
                    edge_kind="rel#kind",
                    doc_sha256=sha,
                ),
            )
            if spec.include_edge
            else ()
        )
        sub_g = StoredDocumentSubgraph(
            graph_namespace=ns,
            doc_sha256=sha,
            vertices=verts,
            edges=edges,
        )
        assert (
            h.local_graph.put_document_subgraph(sub_g).sha256_hex
            == h.aws_graph.put_document_subgraph(sub_g).sha256_hex
        )

    ver = 0
    for idx, lbl in enumerate(overlay_labels):
        ov_v = GraphVertexRecord(
            node_id="ov-shared",
            graph_namespace=ns,
            doc_sha256=None,
            node_kind="entity",
            node_subtype="org" if idx % 2 == 0 else "sub#1",
            canonical_label=lbl,
            external_keys=("doi:10.1/a#1",) if idx % 2 == 0 else ("ein:11-2",),
        )
        ov_e = GraphEdgeRecord(
            edge_id=f"ov-e-{idx}",
            graph_namespace=ns,
            source_id="ov-shared",
            target_id=f"d0-v0-{docs[0].suffix}",
            edge_kind="correlates",
            doc_sha256=None,
        )
        v_loc = h.local_graph.upsert_overlay_batch_cas(
            ns, (ov_v,), (ov_e,), expected_version=ver, updated_at_epoch_ms=idx * 10
        )
        v_aws = h.aws_graph.upsert_overlay_batch_cas(
            ns, (ov_v,), (ov_e,), expected_version=ver, updated_at_epoch_ms=idx * 10
        )
        assert v_loc == v_aws
        ver = v_loc
    return doc_shas


@settings(max_examples=20, deadline=None)
@given(
    ns=_SAFE_TOKEN_ST,
    docs=st.lists(_PROP_DOC_ST, min_size=1, max_size=3),
    overlay_labels=st.lists(_SAFE_TOKEN_ST, min_size=0, max_size=3),
    limit=st.integers(min_value=1, max_value=5),
)
def test_corpus_graph_hypothesis_differential_parity(
    ns: str,
    docs: list[_PropDocSpec],
    overlay_labels: list[str],
    limit: int,
) -> None:
    """INV-BDK-GRAPH-003: Hypothesis oracle asserting 1-to-1 LocalSqlite vs AwsDynamoS3 parity."""
    with tempfile.TemporaryDirectory() as raw_dir:
        h = _build_dual_harness(Path(raw_dir))
        shas = _apply_prop_docs_and_overlay(h, ns, docs, overlay_labels)
        assert h.local_graph.get_overlay_version(ns) == h.aws_graph.get_overlay_version(ns)
        for sha in shas:
            assert h.local_graph.get_document_subgraph(
                ns, sha
            ) == h.aws_graph.get_document_subgraph(ns, sha)
        for kind in ("entity", "claim", "metric"):
            assert h.local_graph.query_vertices_by_kind(
                ns, kind, limit=limit
            ) == h.aws_graph.query_vertices_by_kind(ns, kind, limit=limit)
            assert h.local_graph.query_vertices_by_kind(
                ns, kind, node_subtype="sub#1", limit=limit
            ) == h.aws_graph.query_vertices_by_kind(ns, kind, node_subtype="sub#1", limit=limit)
        for xkey in ("doi:10.1/a#1", "ein:11-2", "rfc:9110"):
            assert h.local_graph.query_vertices_by_external_key(
                ns, xkey, limit=limit
            ) == h.aws_graph.query_vertices_by_external_key(ns, xkey, limit=limit)
        seed_nid = f"d0-v0-{docs[0].suffix}"
        for direction in (GraphTraversalDirection.OUTBOUND, GraphTraversalDirection.INBOUND):
            assert h.local_graph.query_edges(
                ns, seed_nid, direction=direction, limit=limit
            ) == h.aws_graph.query_edges(ns, seed_nid, direction=direction, limit=limit)
            assert h.local_graph.query_edges(
                ns, "ov-shared", direction=direction, edge_kind="correlates", limit=limit
            ) == h.aws_graph.query_edges(
                ns, "ov-shared", direction=direction, edge_kind="correlates", limit=limit
            )
