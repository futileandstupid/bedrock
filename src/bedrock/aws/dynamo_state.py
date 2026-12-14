"""DynamoDB single-table ``OperationalStatePort`` enforcing conditional CAS writes (INV-007)."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Protocol, TypedDict, runtime_checkable

import boto3
from boto3.session import Config as BotoSessionConfig
from jezz.guards import IdentifierStr, InstanceGuard, NonNegativeInt, ShortText, jezz_callable

from bedrock.domain import (
    AwsRegionStr,
    BoundedCasVersion,
    BoundedInlineStateBytes,
    BoundedKeyPageLimit,
    BoundedSdkTimeoutSec,
    CasConflictError,
    DynamoTableNameStr,
    VersionedStateRecord,
    clamp_timeout_sec,
    compute_sha256_hex,
    fits_inline_state_budget,
    next_cas_version,
    verify_content_sha256,
)


class DynamoAttrValue(TypedDict, total=False):
    """Typed DynamoDB AttributeValue subset for string, numeric, and binary fields."""

    S: str
    N: str
    B: bytes


class DynamoGetItemEnvelope(TypedDict, total=False):
    """Typed DynamoDB ``get_item`` wire response envelope."""

    Item: Mapping[str, DynamoAttrValue]


class DynamoQueryEnvelope(TypedDict, total=False):
    """Typed DynamoDB ``query`` wire response envelope."""

    Items: Sequence[Mapping[str, DynamoAttrValue]]


@runtime_checkable
class _AwsErrorCarrier(Protocol):
    response: Mapping[str, Mapping[str, object]]


class _DynamoStateClientProto(Protocol):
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
class _DynamoStateConfig:
    table_name: str
    timeout_sec: int


def _is_conditional_check_failed(exc: Exception) -> bool:
    if isinstance(exc, _AwsErrorCarrier):
        err = exc.response.get("Error")
        if isinstance(err, Mapping):
            return str(err.get("Code", "")) == "ConditionalCheckFailedException"
    return False


def _build_default_dynamo_client(region_name: str, timeout_sec: int) -> _DynamoStateClientProto:
    cfg = BotoSessionConfig(
        connect_timeout=timeout_sec,
        read_timeout=timeout_sec,
        retries={"max_attempts": 3, "mode": "standard"},
    )
    client: _DynamoStateClientProto = boto3.client("dynamodb", region_name=region_name, config=cfg)
    return client


def _pk_sk_item_keys(namespace: str, state_key: str) -> dict[str, DynamoAttrValue]:
    return {
        "pk": {"S": f"NS#{namespace}"},
        "sk": {"S": f"KEY#{state_key}"},
    }


def _serialize_state_item(record: VersionedStateRecord) -> dict[str, DynamoAttrValue]:
    item: dict[str, DynamoAttrValue] = {
        **_pk_sk_item_keys(record.namespace, record.state_key),
        "namespace": {"S": record.namespace},
        "state_key": {"S": record.state_key},
        "version": {"N": str(record.version)},
        "payload_bytes": {"B": record.payload_bytes},
        "payload_sha256": {"S": record.payload_sha256},
        "updated_at_epoch_ms": {"N": str(record.updated_at_epoch_ms)},
    }
    if record.spill_artifact_uri is not None:
        item["spill_artifact_uri"] = {"S": record.spill_artifact_uri}
    return item


def _deserialize_state_item(
    namespace: str,
    state_key: str,
    item: Mapping[str, DynamoAttrValue],
) -> VersionedStateRecord:
    raw_payload = bytes(item["payload_bytes"].get("B", b""))
    sha_hex = str(item["payload_sha256"].get("S", ""))
    if not verify_content_sha256(raw_payload, sha_hex):
        msg = f"SHA-256 payload corruption detected in DynamoDB state '{namespace}/{state_key}'."
        raise ValueError(msg)
    spill_attr = item.get("spill_artifact_uri")
    spill_uri = str(spill_attr["S"]) if spill_attr and "S" in spill_attr else None
    return VersionedStateRecord(
        namespace=namespace,
        state_key=state_key,
        version=int(item["version"].get("N", "1")),
        payload_bytes=raw_payload,
        payload_sha256=sha_hex,
        updated_at_epoch_ms=int(item["updated_at_epoch_ms"].get("N", "0")),
        spill_artifact_uri=spill_uri,
    )


class DynamoOperationalStateStore:
    """PAY_PER_REQUEST DynamoDB single-table ``OperationalStatePort`` enforcing CAS (INV-007)."""

    @jezz_callable
    def __init__(
        self,
        table_name: DynamoTableNameStr,
        *,
        region_name: AwsRegionStr = "us-east-1",
        timeout_sec: BoundedSdkTimeoutSec = 15,
        client: Annotated[_DynamoStateClientProto, InstanceGuard(object)] | None = None,
    ) -> None:
        """Initialize DynamoDB operational state adapter with clamped SDK timeouts."""
        clamped = clamp_timeout_sec(timeout_sec)
        self._cfg: _DynamoStateConfig = _DynamoStateConfig(
            table_name=table_name,
            timeout_sec=clamped,
        )
        self._client: _DynamoStateClientProto = (
            client if client is not None else _build_default_dynamo_client(region_name, clamped)
        )

    @property
    def timeout_sec(self) -> int:
        """Return the clamped SDK connect/read timeout in seconds."""
        return self._cfg.timeout_sec

    @jezz_callable
    def get_state(
        self,
        namespace: IdentifierStr,
        state_key: IdentifierStr,
    ) -> VersionedStateRecord | None:
        """Fetch strongly-consistent ``VersionedStateRecord`` for ``(namespace, state_key)``."""
        resp = self._client.get_item(
            TableName=self._cfg.table_name,
            Key=_pk_sk_item_keys(namespace, state_key),
            ConsistentRead=True,
        )
        item = resp.get("Item")
        if not item:
            return None
        return _deserialize_state_item(namespace, state_key, item)

    def _execute_conditional_put(
        self,
        item: Mapping[str, DynamoAttrValue],
        expected_version: int,
    ) -> None:
        if expected_version == 0:
            self._client.put_item(
                TableName=self._cfg.table_name,
                Item=item,
                ConditionExpression="attribute_not_exists(pk)",
            )
            return
        self._client.put_item(
            TableName=self._cfg.table_name,
            Item=item,
            ConditionExpression="attribute_exists(pk) AND #ver = :expected_ver",
            ExpressionAttributeNames={"#ver": "version"},
            ExpressionAttributeValues={":expected_ver": {"N": str(expected_version)}},
        )

    @jezz_callable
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
        """Conditionally advance DynamoDB state from ``expected_version`` by 1."""
        if not fits_inline_state_budget(len(payload_bytes)):
            msg = f"DynamoDB state payload ({len(payload_bytes)} bytes) exceeds 256 KiB ceiling."
            raise ValueError(msg)
        record = VersionedStateRecord(
            namespace=namespace,
            state_key=state_key,
            version=next_cas_version(expected_version),
            payload_bytes=payload_bytes,
            payload_sha256=compute_sha256_hex(payload_bytes),
            updated_at_epoch_ms=updated_at_epoch_ms,
            spill_artifact_uri=spill_artifact_uri,
        )
        try:
            self._execute_conditional_put(_serialize_state_item(record), expected_version)
        except Exception as exc:
            if _is_conditional_check_failed(exc):
                msg = (
                    f"DynamoDB CAS conflict on '{namespace}/{state_key}' "
                    f"at expected_version={expected_version}."
                )
                raise CasConflictError(msg) from exc
            raise
        return record

    @jezz_callable
    def list_namespace_keys(
        self,
        namespace: IdentifierStr,
        *,
        limit: BoundedKeyPageLimit = 100,
    ) -> tuple[IdentifierStr, ...]:
        """Query lexicographically ordered ``state_key`` identifiers in ``namespace``."""
        resp = self._client.query(
            TableName=self._cfg.table_name,
            KeyConditionExpression="pk = :pk AND begins_with(sk, :sk_prefix)",
            ExpressionAttributeValues={
                ":pk": {"S": f"NS#{namespace}"},
                ":sk_prefix": {"S": "KEY#"},
            },
            ScanIndexForward=True,
            Limit=limit,
        )
        items = resp.get("Items") or ()
        return tuple(str(row["state_key"].get("S", "")) for row in items if "state_key" in row)
