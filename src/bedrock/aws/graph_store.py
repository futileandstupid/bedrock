"""Single-table DynamoDB + S3 lake ``CorpusGraphPort`` adapter (INV-BDK-GRAPH-003)."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Protocol, runtime_checkable

import boto3
from boto3.session import Config as BotoSessionConfig
from jezz.guards import (
    IdentifierStr,
    InstanceGuard,
    NonNegativeInt,
    ShortText,
    jezz_callable,
)
from pydantic import Field

from bedrock.aws.dynamo_state import (
    DynamoAttrValue,
    DynamoGetItemEnvelope,
    DynamoQueryEnvelope,
)
from bedrock.domain import (
    ArtifactLakePort,
    ArtifactWriteReceipt,
    AwsRegionStr,
    BoundedCasVersion,
    BoundedGraphQueryLimit,
    BoundedSdkTimeoutSec,
    CasConflictError,
    DynamoTableNameStr,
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


@runtime_checkable
class _AwsErrorCarrier(Protocol):
    response: Mapping[str, Mapping[str, object]]


class DynamoGraphClientProto(Protocol):
    """Single-table DynamoDB protocol (get_item, put_item, query; zero Scan or GSIs)."""

    def get_item(
        self,
        *,
        TableName: str,
        Key: Mapping[str, DynamoAttrValue],
        ConsistentRead: bool = True,
    ) -> DynamoGetItemEnvelope: ...

    def put_item(
        self,
        *,
        TableName: str,
        Item: Mapping[str, DynamoAttrValue],
        ConditionExpression: str,
        ExpressionAttributeNames: Mapping[str, str] | None = None,
        ExpressionAttributeValues: Mapping[str, DynamoAttrValue] | None = None,
    ) -> Mapping[str, str]: ...

    def query(
        self,
        *,
        TableName: str,
        KeyConditionExpression: str,
        ExpressionAttributeValues: Mapping[str, DynamoAttrValue],
        ScanIndexForward: bool = True,
        Limit: int = 100,
    ) -> DynamoQueryEnvelope: ...


@dataclass(frozen=True)
class _AwsGraphConfig:
    table_name: str
    artifact_lake: ArtifactLakePort
    timeout_sec: int


@dataclass(frozen=True)
class _EdgeQuerySpec:
    graph_namespace: str
    node_id: str
    is_outbound: bool
    edge_kind: str
    limit: int


def _esc(token: str) -> str:
    return token.replace("%", "%25").replace("#", "%23")


def _is_cond_failed(exc: Exception) -> bool:
    if isinstance(exc, _AwsErrorCarrier):
        err = exc.response.get("Error")
        if isinstance(err, Mapping):
            return str(err.get("Code", "")) == "ConditionalCheckFailedException"
    return False


def _build_default_dynamo_graph_client(
    region_name: str,
    timeout_sec: int,
) -> DynamoGraphClientProto:
    cfg = BotoSessionConfig(
        connect_timeout=timeout_sec,
        read_timeout=timeout_sec,
        retries={"max_attempts": 3, "mode": "standard"},
    )
    client: DynamoGraphClientProto = boto3.client("dynamodb", region_name=region_name, config=cfg)
    return client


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


def _fetch_dynamo_item(
    client: DynamoGraphClientProto,
    table_name: str,
    pk: str,
    sk: str,
) -> Mapping[str, DynamoAttrValue] | None:
    resp = client.get_item(
        TableName=table_name,
        Key={"pk": {"S": pk}, "sk": {"S": sk}},
        ConsistentRead=True,
    )
    return resp.get("Item")


def _get_dynamo_vertex(
    client: DynamoGraphClientProto,
    table_name: str,
    graph_namespace: str,
    node_id: str,
) -> GraphVertexRecord | None:
    item = _fetch_dynamo_item(
        client,
        table_name,
        f"GNS#{_esc(graph_namespace)}#VTX",
        f"ID#{node_id}",
    )
    if not item or "vertex_json" not in item:
        return None
    return GraphVertexRecord.model_validate_json(str(item["vertex_json"].get("S", "")))


def _get_dynamo_edge(
    client: DynamoGraphClientProto,
    table_name: str,
    graph_namespace: str,
    edge_id: str,
) -> GraphEdgeRecord | None:
    item = _fetch_dynamo_item(
        client,
        table_name,
        f"GNS#{_esc(graph_namespace)}#EDG",
        f"E#{edge_id}",
    )
    if not item or "edge_json" not in item:
        return None
    return GraphEdgeRecord.model_validate_json(str(item["edge_json"].get("S", "")))


def _put_versioned_item(
    client: DynamoGraphClientProto,
    table_name: str,
    pk: str,
    sk: str,
    attrs: Mapping[str, DynamoAttrValue],
) -> None:
    existing = _fetch_dynamo_item(client, table_name, pk, sk)
    base_item: dict[str, DynamoAttrValue] = {"pk": {"S": pk}, "sk": {"S": sk}, **attrs}
    if existing is None:
        base_item["version"] = {"N": "1"}
        client.put_item(
            TableName=table_name,
            Item=base_item,
            ConditionExpression="attribute_not_exists(pk)",
        )
        return
    prev_ver = int(existing.get("version", {}).get("N", "1"))
    base_item["version"] = {"N": str(prev_ver + 1)}
    client.put_item(
        TableName=table_name,
        Item=base_item,
        ConditionExpression="attribute_exists(pk) AND #ver = :expected_ver",
        ExpressionAttributeNames={"#ver": "version"},
        ExpressionAttributeValues={":expected_ver": {"N": str(prev_ver)}},
    )


def _index_vertex_items(
    client: DynamoGraphClientProto,
    table_name: str,
    vertex: GraphVertexRecord,
) -> None:
    ns_esc = _esc(vertex.graph_namespace)
    attrs: dict[str, DynamoAttrValue] = {
        "node_id": {"S": vertex.node_id},
        "vertex_json": {"S": vertex.model_dump_json()},
    }
    if vertex.doc_sha256 is not None:
        attrs["doc_sha256"] = {"S": vertex.doc_sha256}
    _put_versioned_item(client, table_name, f"GNS#{ns_esc}#VTX", f"ID#{vertex.node_id}", attrs)
    kind_pk = f"GNS#{ns_esc}#KIND#{_esc(vertex.node_kind)}"
    idx_attrs: dict[str, DynamoAttrValue] = {"node_id": {"S": vertex.node_id}}
    _put_versioned_item(client, table_name, kind_pk, f"ALL#ID#{vertex.node_id}", idx_attrs)
    sub_sk = f"SUB#{_esc(vertex.node_subtype)}#ID#{vertex.node_id}"
    _put_versioned_item(client, table_name, kind_pk, sub_sk, idx_attrs)
    for xkey in vertex.external_keys:
        x_pk = f"GNS#{ns_esc}#XKEY#{_esc(xkey)}"
        _put_versioned_item(client, table_name, x_pk, f"ID#{vertex.node_id}", idx_attrs)


def _index_edge_items(
    client: DynamoGraphClientProto,
    table_name: str,
    edge: GraphEdgeRecord,
) -> None:
    ns_esc = _esc(edge.graph_namespace)
    attrs: dict[str, DynamoAttrValue] = {
        "edge_id": {"S": edge.edge_id},
        "edge_json": {"S": edge.model_dump_json()},
    }
    if edge.doc_sha256 is not None:
        attrs["doc_sha256"] = {"S": edge.doc_sha256}
    _put_versioned_item(client, table_name, f"GNS#{ns_esc}#EDG", f"E#{edge.edge_id}", attrs)
    idx_attrs: dict[str, DynamoAttrValue] = {"edge_id": {"S": edge.edge_id}}
    kind_esc = _esc(edge.edge_kind)
    out_pk = f"GNS#{ns_esc}#OUT#{_esc(edge.source_id)}"
    _put_versioned_item(client, table_name, out_pk, f"ALL#E#{edge.edge_id}", idx_attrs)
    _put_versioned_item(client, table_name, out_pk, f"KIND#{kind_esc}#E#{edge.edge_id}", idx_attrs)
    in_pk = f"GNS#{ns_esc}#IN#{_esc(edge.target_id)}"
    _put_versioned_item(client, table_name, in_pk, f"ALL#E#{edge.edge_id}", idx_attrs)
    _put_versioned_item(client, table_name, in_pk, f"KIND#{kind_esc}#E#{edge.edge_id}", idx_attrs)


def _assert_dynamo_no_foreign_doc_collisions(
    client: DynamoGraphClientProto,
    table_name: str,
    subgraph: StoredDocumentSubgraph,
) -> None:
    ns_esc = _esc(subgraph.graph_namespace)
    for vertex in subgraph.vertices:
        existing = _fetch_dynamo_item(
            client,
            table_name,
            f"GNS#{ns_esc}#VTX",
            f"ID#{vertex.node_id}",
        )
        if existing is not None and existing.get("doc_sha256", {}).get("S") != subgraph.doc_sha256:
            msg = f"Vertex '{vertex.node_id}' already exists under another stratum."
            raise ValueError(msg)
    for edge in subgraph.edges:
        e_item = _fetch_dynamo_item(client, table_name, f"GNS#{ns_esc}#EDG", f"E#{edge.edge_id}")
        if e_item is not None and e_item.get("doc_sha256", {}).get("S") != subgraph.doc_sha256:
            msg = f"Edge '{edge.edge_id}' already exists under another stratum."
            raise ValueError(msg)


def _assert_dynamo_no_gd_collisions(
    client: DynamoGraphClientProto,
    table_name: str,
    graph_namespace: str,
    vertices: Sequence[GraphVertexRecord],
    edges: Sequence[GraphEdgeRecord],
) -> None:
    ns_esc = _esc(graph_namespace)
    for vertex in vertices:
        existing = _fetch_dynamo_item(
            client,
            table_name,
            f"GNS#{ns_esc}#VTX",
            f"ID#{vertex.node_id}",
        )
        if existing is not None and "doc_sha256" in existing:
            msg = (
                f"Overlay cannot overwrite immutable G_d vertex '{vertex.node_id}' "
                f"(sealed by doc_sha256='{existing['doc_sha256'].get('S', '')}')."
            )
            raise ValueError(msg)
    for edge in edges:
        e_item = _fetch_dynamo_item(client, table_name, f"GNS#{ns_esc}#EDG", f"E#{edge.edge_id}")
        if e_item is not None and "doc_sha256" in e_item:
            msg = (
                f"Overlay cannot overwrite immutable G_d edge '{edge.edge_id}' "
                f"(sealed by doc_sha256='{e_item['doc_sha256'].get('S', '')}')."
            )
            raise ValueError(msg)


def _put_overlay_meta_cas(
    client: DynamoGraphClientProto,
    table_name: str,
    graph_namespace: str,
    expected_version: int,
    new_version: int,
    updated_at_epoch_ms: int,
) -> None:
    item: dict[str, DynamoAttrValue] = {
        "pk": {"S": f"GNS#{_esc(graph_namespace)}#META"},
        "sk": {"S": "OVERLAY#VER"},
        "version": {"N": str(new_version)},
        "updated_at_epoch_ms": {"N": str(updated_at_epoch_ms)},
    }
    try:
        if expected_version == 0:
            client.put_item(
                TableName=table_name,
                Item=item,
                ConditionExpression="attribute_not_exists(pk)",
            )
            return
        client.put_item(
            TableName=table_name,
            Item=item,
            ConditionExpression="attribute_exists(pk) AND #ver = :expected_ver",
            ExpressionAttributeNames={"#ver": "version"},
            ExpressionAttributeValues={":expected_ver": {"N": str(expected_version)}},
        )
    except Exception as exc:
        if _is_cond_failed(exc):
            msg = (
                f"DynamoDB overlay CAS conflict on '{graph_namespace}' "
                f"at expected_version={expected_version}."
            )
            raise CasConflictError(msg) from exc
        raise


def _vertex_matches_kind(
    vtx: GraphVertexRecord | None,
    node_kind: str,
    node_subtype: str,
) -> bool:
    if vtx is None or vtx.node_kind != node_kind:
        return False
    return not node_subtype or vtx.node_subtype == node_subtype


def _query_dynamo_vertices_by_kind(
    client: DynamoGraphClientProto,
    table_name: str,
    graph_namespace: str,
    node_kind: str,
    node_subtype: str,
    clamped_limit: int,
) -> tuple[GraphVertexRecord, ...]:
    sk_prefix = f"SUB#{_esc(node_subtype)}#ID#" if node_subtype else "ALL#ID#"
    resp = client.query(
        TableName=table_name,
        KeyConditionExpression="pk = :pk AND begins_with(sk, :sk_prefix)",
        ExpressionAttributeValues={
            ":pk": {"S": f"GNS#{_esc(graph_namespace)}#KIND#{_esc(node_kind)}"},
            ":sk_prefix": {"S": sk_prefix},
        },
        ScanIndexForward=True,
        Limit=min(max(clamped_limit * 2, 32), 1000),
    )
    matched: list[GraphVertexRecord] = []
    for row in resp.get("Items") or ():
        nid = str(row.get("node_id", {}).get("S", ""))
        vtx = _get_dynamo_vertex(client, table_name, graph_namespace, nid) if nid else None
        if vtx is not None and _vertex_matches_kind(vtx, node_kind, node_subtype):
            matched.append(vtx)
            if len(matched) >= clamped_limit:
                break
    return tuple(matched)


def _query_dynamo_vertices_by_xkey(
    client: DynamoGraphClientProto,
    table_name: str,
    graph_namespace: str,
    cleaned_key: str,
    clamped_limit: int,
) -> tuple[GraphVertexRecord, ...]:
    resp = client.query(
        TableName=table_name,
        KeyConditionExpression="pk = :pk AND begins_with(sk, :sk_prefix)",
        ExpressionAttributeValues={
            ":pk": {"S": f"GNS#{_esc(graph_namespace)}#XKEY#{_esc(cleaned_key)}"},
            ":sk_prefix": {"S": "ID#"},
        },
        ScanIndexForward=True,
        Limit=min(max(clamped_limit * 2, 32), 1000),
    )
    matched: list[GraphVertexRecord] = []
    for row in resp.get("Items") or ():
        nid = str(row.get("node_id", {}).get("S", ""))
        vtx = _get_dynamo_vertex(client, table_name, graph_namespace, nid) if nid else None
        if vtx is not None and cleaned_key in vtx.external_keys:
            matched.append(vtx)
            if len(matched) >= clamped_limit:
                break
    return tuple(matched)


def _edge_matches_spec(edge: GraphEdgeRecord | None, spec: _EdgeQuerySpec) -> bool:
    if edge is None:
        return False
    endpoint = edge.source_id if spec.is_outbound else edge.target_id
    if endpoint != spec.node_id:
        return False
    return not spec.edge_kind or edge.edge_kind == spec.edge_kind


def _query_dynamo_edges(
    client: DynamoGraphClientProto,
    table_name: str,
    spec: _EdgeQuerySpec,
) -> tuple[GraphEdgeRecord, ...]:
    dir_tag = "OUT" if spec.is_outbound else "IN"
    sk_prefix = f"KIND#{_esc(spec.edge_kind)}#E#" if spec.edge_kind else "ALL#E#"
    resp = client.query(
        TableName=table_name,
        KeyConditionExpression="pk = :pk AND begins_with(sk, :sk_prefix)",
        ExpressionAttributeValues={
            ":pk": {"S": f"GNS#{_esc(spec.graph_namespace)}#{dir_tag}#{_esc(spec.node_id)}"},
            ":sk_prefix": {"S": sk_prefix},
        },
        ScanIndexForward=True,
        Limit=min(max(spec.limit * 2, 32), 1000),
    )
    matched: list[GraphEdgeRecord] = []
    for row in resp.get("Items") or ():
        eid = str(row.get("edge_id", {}).get("S", ""))
        edge = _get_dynamo_edge(client, table_name, spec.graph_namespace, eid) if eid else None
        if edge is not None and _edge_matches_spec(edge, spec):
            matched.append(edge)
            if len(matched) >= spec.limit:
                break
    return tuple(matched)


class _AwsCorpusGraphQueries:
    """Read-only indexed query plane for ``AwsDynamoS3CorpusGraph`` (zero Scan)."""

    def __init__(self, cfg: _AwsGraphConfig, client: DynamoGraphClientProto) -> None:
        self._cfg: _AwsGraphConfig = cfg
        self._client: DynamoGraphClientProto = client

    @jezz_callable
    def get_document_subgraph(
        self,
        graph_namespace: IdentifierStr,
        doc_sha256: Sha256HexStr,
    ) -> StoredDocumentSubgraph | None:
        """Retrieve a sealed ``StoredDocumentSubgraph`` for ``(graph_namespace, doc_sha256)``."""
        item = _fetch_dynamo_item(
            self._client,
            self._cfg.table_name,
            f"GNS#{_esc(graph_namespace)}#DOC",
            f"SHA#{doc_sha256}",
        )
        if not item or "subgraph_sha256" not in item:
            return None
        blob_sha = str(item["subgraph_sha256"].get("S", ""))
        blob = self._cfg.artifact_lake.get_blob(blob_sha)
        return StoredDocumentSubgraph.model_validate_json(blob.decode("utf-8"))

    @jezz_callable
    def get_vertex(
        self,
        graph_namespace: IdentifierStr,
        node_id: IdentifierStr,
    ) -> GraphVertexRecord | None:
        """Fetch vertex ``node_id`` in ``graph_namespace`` or ``None`` if absent."""
        return _get_dynamo_vertex(self._client, self._cfg.table_name, graph_namespace, node_id)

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
        return _query_dynamo_vertices_by_kind(
            self._client,
            self._cfg.table_name,
            graph_namespace,
            node_kind,
            node_subtype,
            clamp_graph_query_limit(limit),
        )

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
        return _query_dynamo_vertices_by_xkey(
            self._client,
            self._cfg.table_name,
            graph_namespace,
            cleaned,
            clamp_graph_query_limit(limit),
        )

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
        spec = _EdgeQuerySpec(
            graph_namespace=graph_namespace,
            node_id=node_id,
            is_outbound=(direction == GraphTraversalDirection.OUTBOUND),
            edge_kind=edge_kind,
            limit=clamp_graph_query_limit(limit),
        )
        return _query_dynamo_edges(self._client, self._cfg.table_name, spec)


class AwsDynamoS3CorpusGraph(_AwsCorpusGraphQueries):
    """Single-table DynamoDB + S3 lake ``CorpusGraphPort`` adapter (INV-BDK-GRAPH-003)."""

    @jezz_callable
    def __init__(
        self,
        table_name: DynamoTableNameStr,
        artifact_lake: Annotated[ArtifactLakePort, InstanceGuard(object)],
        *,
        region_name: AwsRegionStr = "us-east-1",
        timeout_sec: BoundedSdkTimeoutSec = 15,
        client: Annotated[DynamoGraphClientProto, InstanceGuard(object)] | None = None,
    ) -> None:
        """Initialize single-table DynamoDB + S3 property-graph adapter."""
        clamped = clamp_timeout_sec(timeout_sec)
        active_client = (
            client
            if client is not None
            else _build_default_dynamo_graph_client(region_name, clamped)
        )
        super().__init__(
            _AwsGraphConfig(
                table_name=table_name,
                artifact_lake=artifact_lake,
                timeout_sec=clamped,
            ),
            active_client,
        )

    @property
    def timeout_sec(self) -> int:
        """Return the clamped SDK connect/read timeout in seconds."""
        return self._cfg.timeout_sec

    @jezz_callable
    def put_document_subgraph(
        self,
        subgraph: StoredDocumentSubgraph,
    ) -> ArtifactWriteReceipt:
        """Seal and index an immutable per-document subgraph (G_d) idempotently."""
        _verify_subgraph_spans_against_lake(subgraph, self._cfg.artifact_lake)
        blob_bytes = serialize_canonical_subgraph(subgraph)
        subgraph_sha = compute_sha256_hex(blob_bytes)
        doc_pk = f"GNS#{_esc(subgraph.graph_namespace)}#DOC"
        doc_sk = f"SHA#{subgraph.doc_sha256}"
        existing = _fetch_dynamo_item(self._client, self._cfg.table_name, doc_pk, doc_sk)
        if existing is not None:
            prior_sha = str(existing.get("subgraph_sha256", {}).get("S", ""))
            if prior_sha != subgraph_sha:
                msg = (
                    f"Subgraph ({subgraph.graph_namespace}, {subgraph.doc_sha256}) was "
                    f"already sealed with SHA-256 '{prior_sha}' (got '{subgraph_sha}')."
                )
                raise ValueError(msg)
            return self._cfg.artifact_lake.put_blob(blob_bytes, media_type="application/json")
        _assert_dynamo_no_foreign_doc_collisions(self._client, self._cfg.table_name, subgraph)
        receipt = self._cfg.artifact_lake.put_blob(blob_bytes, media_type="application/json")
        for vertex in subgraph.vertices:
            _index_vertex_items(self._client, self._cfg.table_name, vertex)
        for edge in subgraph.edges:
            _index_edge_items(self._client, self._cfg.table_name, edge)
        _put_versioned_item(
            self._client,
            self._cfg.table_name,
            doc_pk,
            doc_sk,
            {"subgraph_sha256": {"S": subgraph_sha}},
        )
        return receipt

    @jezz_callable
    def get_overlay_version(
        self,
        graph_namespace: IdentifierStr,
    ) -> BoundedCasVersion:
        """Return active optimistic-CAS overlay version for ``graph_namespace`` (0 if empty)."""
        item = _fetch_dynamo_item(
            self._client,
            self._cfg.table_name,
            f"GNS#{_esc(graph_namespace)}#META",
            "OVERLAY#VER",
        )
        if not item or "version" not in item:
            return 0
        return int(item["version"].get("N", "0"))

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
        current_ver = self.get_overlay_version(graph_namespace)
        if not admits_cas_transition(current_ver, expected_version):
            msg = (
                f"DynamoDB overlay CAS conflict on '{graph_namespace}': "
                f"expected_version={expected_version}, active_version={current_ver}."
            )
            raise CasConflictError(msg)
        _assert_dynamo_no_gd_collisions(
            self._client,
            self._cfg.table_name,
            graph_namespace,
            vertices,
            edges,
        )
        new_ver = next_cas_version(expected_version)
        _put_overlay_meta_cas(
            self._client,
            self._cfg.table_name,
            graph_namespace,
            expected_version,
            new_ver,
            updated_at_epoch_ms,
        )
        for vertex in vertices:
            _index_vertex_items(self._client, self._cfg.table_name, vertex)
        for edge in edges:
            _index_edge_items(self._client, self._cfg.table_name, edge)
        return new_ver
