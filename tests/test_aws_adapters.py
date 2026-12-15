"""Deterministic contract-fake tests for ``bedrock.aws`` S3, DynamoDB, and reconciler."""

import base64
import io
import textwrap
from collections.abc import Mapping
from dataclasses import dataclass, field

import pytest
from jezz.guards import BudgetExceededError

from bedrock.aws import (
    AwsReconciliationReport,
    BedrockPartialReconcileError,
    DynamoAttrValue,
    DynamoDescribeTableEnvelope,
    DynamoGetItemEnvelope,
    DynamoOperationalStateStore,
    DynamoQueryEnvelope,
    DynamoTableBody,
    S3ArtifactLake,
    S3GetObjectEnvelope,
    S3HeadObjectEnvelope,
    S3PublicAccessBlockEnvelope,
    S3SseConfigBody,
    S3SseDefaultRule,
    S3SseEnvelope,
    S3VersioningEnvelope,
    execute_aws_reconciliation,
)
from bedrock.domain import (
    MAX_INLINE_STATE_BYTES,
    ArtifactLakePort,
    BedrockActionKind,
    BedrockManifest,
    CasConflictError,
    OperationalStatePort,
    compute_sha256_hex,
    parse_bedrock_manifest_toml,
)


class _FakeAwsClientError(Exception):
    """Structured AWS ClientError fake carrying an Error.Code response dictionary."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.response: dict[str, dict[str, str]] = {"Error": {"Code": code, "Message": message}}


class _FakeS3ObjectClient:
    """In-memory S3 object client fake for ``S3ArtifactLake`` contract verification."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], tuple[bytes, str, str, dict[str, str]]] = {}

    def put_object(self, **kwargs: object) -> Mapping[str, str]:
        bucket = str(kwargs["Bucket"])
        key = str(kwargs["Key"])
        raw_body = kwargs["Body"]
        body = raw_body if isinstance(raw_body, bytes) else bytes(str(raw_body), "utf-8")
        content_type = str(kwargs.get("ContentType", "application/octet-stream"))
        checksum = str(kwargs.get("ChecksumSHA256", ""))
        raw_meta = kwargs.get("Metadata")
        meta = (
            {str(k): str(v) for k, v in raw_meta.items()} if isinstance(raw_meta, Mapping) else {}
        )
        self.objects[(bucket, key)] = (body, content_type, checksum, meta)
        return {"ChecksumSHA256": checksum}

    def get_object(self, *, Bucket: str, Key: str) -> S3GetObjectEnvelope:
        entry = self.objects.get((Bucket, Key))
        if entry is None:
            raise _FakeAwsClientError("NoSuchKey", f"Missing S3 key '{Key}'.")
        body, content_type, checksum, meta = entry
        return {
            "Body": io.BytesIO(body),
            "ContentLength": len(body),
            "ContentType": content_type,
            "ChecksumSHA256": checksum,
            "Metadata": meta,
        }

    def head_object(self, *, Bucket: str, Key: str) -> S3HeadObjectEnvelope:
        entry = self.objects.get((Bucket, Key))
        if entry is None:
            raise _FakeAwsClientError("404", f"Missing S3 object '{Key}'.")
        body, content_type, checksum, meta = entry
        return {
            "ContentLength": len(body),
            "ContentType": content_type,
            "ChecksumSHA256": checksum,
            "Metadata": meta,
        }


class _ControlledByteStream:
    """Chunk-capped readable byte stream fake tracking read calls for INV-012 verification."""

    def __init__(self, data: bytes, *, max_chunk: int = 65_536) -> None:
        self._data: bytes = data
        self._offset: int = 0
        self._max_chunk: int = max_chunk
        self.read_calls: int = 0

    def read(self, amt: int) -> bytes:
        self.read_calls += 1
        step = min(amt, self._max_chunk)
        chunk = self._data[self._offset : self._offset + step]
        self._offset += len(chunk)
        return chunk


class _ControlledS3GetClient(_FakeS3ObjectClient):
    """S3 object client fake allowing explicit ContentLength and stream chunk overrides."""

    def __init__(self) -> None:
        super().__init__()
        self.override_response: S3GetObjectEnvelope | None = None

    def get_object(self, *, Bucket: str, Key: str) -> S3GetObjectEnvelope:
        if self.override_response is not None:
            return self.override_response
        return super().get_object(Bucket=Bucket, Key=Key)


class _FakeDynamoStateClient:
    """In-memory DynamoDB item client fake enforcing conditional CAS expressions."""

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
                raise _FakeAwsClientError("ConditionalCheckFailedException", "Item exists.")
            self.items[(TableName, pk, sk)] = dict(Item)
            return {"Status": "OK"}
        expected_n = (
            ExpressionAttributeValues[":expected_ver"].get("N", "")
            if ExpressionAttributeValues is not None
            else ""
        )
        if existing is None or existing["version"].get("N", "") != expected_n:
            raise _FakeAwsClientError("ConditionalCheckFailedException", "Version mismatch.")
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


@dataclass
class _S3AdminState:
    bucket_exists: bool = False
    public_access_block: dict[str, bool] = field(default_factory=dict)
    sse_algorithm: str = ""
    versioning_status: str = ""
    fail_on: str = ""
    mutations: list[str] = field(default_factory=list)


class _FakeS3ReadAdmin:
    """Read-only observation half of the S3 control-plane contract fake."""

    def __init__(self, state: _S3AdminState) -> None:
        self._state: _S3AdminState = state

    def head_bucket(self, *, Bucket: str) -> Mapping[str, str]:
        if not self._state.bucket_exists:
            raise _FakeAwsClientError("404", f"No bucket '{Bucket}'.")
        return {"Bucket": Bucket}

    def get_public_access_block(self, *, Bucket: str) -> S3PublicAccessBlockEnvelope:
        _ = Bucket
        if not self._state.public_access_block:
            raise _FakeAwsClientError("NoSuchPublicAccessBlockConfiguration", "Unset.")
        return {"PublicAccessBlockConfiguration": dict(self._state.public_access_block)}

    def get_bucket_encryption(self, *, Bucket: str) -> S3SseEnvelope:
        _ = Bucket
        if not self._state.sse_algorithm:
            raise _FakeAwsClientError("ServerSideEncryptionConfigurationNotFoundError", "Unset.")
        rule: S3SseDefaultRule = {
            "ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": self._state.sse_algorithm}
        }
        return {"ServerSideEncryptionConfiguration": {"Rules": (rule,)}}

    def get_bucket_versioning(self, *, Bucket: str) -> S3VersioningEnvelope:
        _ = Bucket
        return {"Status": self._state.versioning_status} if self._state.versioning_status else {}


class _FakeS3AdminClient(_FakeS3ReadAdmin):
    """Mutating convergence half of the S3 control-plane contract fake."""

    def create_bucket(self, **kwargs: object) -> Mapping[str, str]:
        if self._state.fail_on == "create_bucket":
            raise _FakeAwsClientError("AccessDenied", "create_bucket denied")
        b_name = str(kwargs["Bucket"])
        self._state.bucket_exists = True
        self._state.mutations.append(f"create_bucket:{b_name}")
        return {"Location": f"/{b_name}"}

    def put_public_access_block(
        self,
        *,
        Bucket: str,
        PublicAccessBlockConfiguration: Mapping[str, bool],
    ) -> Mapping[str, str]:
        if self._state.fail_on == "put_pab":
            raise _FakeAwsClientError("AccessDenied", "put_public_access_block denied")
        self._state.public_access_block = dict(PublicAccessBlockConfiguration)
        self._state.mutations.append(f"put_pab:{Bucket}")
        return {"Bucket": Bucket}

    def put_bucket_encryption(
        self,
        *,
        Bucket: str,
        ServerSideEncryptionConfiguration: S3SseConfigBody,
    ) -> Mapping[str, str]:
        _ = ServerSideEncryptionConfiguration
        if self._state.fail_on == "put_sse":
            raise _FakeAwsClientError("AccessDenied", "put_bucket_encryption denied")
        self._state.sse_algorithm = "AES256"
        self._state.mutations.append(f"put_sse:{Bucket}")
        return {"Bucket": Bucket}

    def put_bucket_versioning(
        self,
        *,
        Bucket: str,
        VersioningConfiguration: Mapping[str, str],
    ) -> Mapping[str, str]:
        if self._state.fail_on == "put_ver":
            raise _FakeAwsClientError("AccessDenied", "put_bucket_versioning denied")
        self._state.versioning_status = VersioningConfiguration["Status"]
        self._state.mutations.append(f"put_ver:{Bucket}")
        return {"Bucket": Bucket}


@dataclass
class _DynamoAdminState:
    table_exists: bool = False
    billing_mode: str | None = "PAY_PER_REQUEST"
    deletion_protection: bool = False
    mutations: list[str] = field(default_factory=list)


class _FakeDynamoAdminClient:
    """In-memory DynamoDB control-plane fake for bootstrap reconciliation tests."""

    def __init__(self, state: _DynamoAdminState) -> None:
        self._state: _DynamoAdminState = state

    def describe_table(self, *, TableName: str) -> DynamoDescribeTableEnvelope:
        if not self._state.table_exists:
            raise _FakeAwsClientError("ResourceNotFoundException", f"No table '{TableName}'.")
        tbl: DynamoTableBody = {
            "TableName": TableName,
            "DeletionProtectionEnabled": self._state.deletion_protection,
        }
        if self._state.billing_mode is not None:
            tbl["BillingModeSummary"] = (
                {"BillingMode": self._state.billing_mode} if self._state.billing_mode else {}
            )
        return {"Table": tbl}

    def create_table(self, **kwargs: object) -> Mapping[str, str]:
        t_name = str(kwargs["TableName"])
        self._state.table_exists = True
        self._state.billing_mode = str(kwargs.get("BillingMode", "PAY_PER_REQUEST"))
        self._state.deletion_protection = bool(kwargs.get("DeletionProtectionEnabled", False))
        self._state.mutations.append(f"create_table:{t_name}")
        return {"TableName": t_name}

    def update_table(
        self,
        *,
        TableName: str,
        DeletionProtectionEnabled: bool,
    ) -> Mapping[str, str]:
        self._state.deletion_protection = DeletionProtectionEnabled
        self._state.mutations.append(f"update_table:{TableName}")
        return {"TableName": TableName}


def _sample_west_manifest() -> BedrockManifest:
    return parse_bedrock_manifest_toml(
        textwrap.dedent(
            """\
            schema_version = "1.0"
            aws_region = "us-west-2"
            timeout_sec = 18

            [lake]
            bucket_name = "futile-bedrock-west"
            key_prefix = "v1"
            enforce_versioning = true
            sse_algorithm = "AES256"

            [state]
            table_name = "futile_bedrock_state"

            [index]
            storage_uri = "s3://futile-bedrock-west/lancedb"
            table_name = "passages"
            """
        )
    )


def test_s3_and_dynamo_contract_fakes() -> None:
    """INV-007: S3ArtifactLake enforces clamped timeouts, SHA-256 checks, and deduplication."""
    fake_s3 = _FakeS3ObjectClient()
    lake = S3ArtifactLake(
        "futile-bedrock-lake",
        key_prefix="v1",
        region_name="us-east-1",
        timeout_sec=20,
        client=fake_s3,
    )
    assert isinstance(lake, ArtifactLakePort)
    assert lake.timeout_sec == 20

    blob = b"s3-archived-source-snapshot"
    digest = compute_sha256_hex(blob)
    assert lake.head_blob(digest) is None

    rcpt1 = lake.put_blob(blob, media_type="application/json")
    assert rcpt1.deduplicated is False
    assert rcpt1.artifact_uri == f"s3://futile-bedrock-lake/v1/sha256/{digest[:2]}/{digest}"

    rcpt2 = lake.put_blob(blob, media_type="application/json")
    assert rcpt2.deduplicated is True
    assert lake.get_blob(digest) == blob

    head_ref = lake.head_blob(digest)
    assert head_ref is not None and head_ref.scheme == "s3" and head_ref.size_bytes == len(blob)

    spill = lake.spill_tool_output("oversized-" * 80, preview_bytes=256)
    assert spill.truncated is True
    assert lake.get_blob(spill.sha256_hex).decode("utf-8") == "oversized-" * 80

    with pytest.raises(FileNotFoundError):
        lake.get_blob(compute_sha256_hex(b"missing"))

    key = f"v1/sha256/{digest[:2]}/{digest}"
    bad_b64 = base64.b64encode(bytes.fromhex(compute_sha256_hex(b"tampered"))).decode("ascii")
    fake_s3.objects[("futile-bedrock-lake", key)] = (
        b"tampered",
        "application/json",
        bad_b64,
        {"sha256": compute_sha256_hex(b"tampered")},
    )
    with pytest.raises(ValueError, match="SHA-256"):
        lake.get_blob(digest)
    with pytest.raises(ValueError, match="SHA-256"):
        lake.head_blob(digest)


def test_s3_lake_prechecked_content_length_and_chunked_truncation() -> None:
    """INV-012: S3ArtifactLake pre-checks ContentLength, loops chunks, and separates truncation."""
    ctrl_s3 = _ControlledS3GetClient()
    lake = S3ArtifactLake("futile-bedrock-lake", key_prefix="v1", client=ctrl_s3)
    payload = b"chunked-s3-verified-payload"
    digest = compute_sha256_hex(payload)

    oversized_stream = _ControlledByteStream(b"never-read")
    ctrl_s3.override_response = {"Body": oversized_stream, "ContentLength": 67_108_865}
    with pytest.raises(BudgetExceededError, match="ContentLength"):
        lake.get_blob(digest)
    assert oversized_stream.read_calls == 0

    chunked_stream = _ControlledByteStream(payload, max_chunk=5)
    ctrl_s3.override_response = {"Body": chunked_stream, "ContentLength": len(payload)}
    assert lake.get_blob(digest) == payload
    assert chunked_stream.read_calls >= 6

    truncated_stream = _ControlledByteStream(payload[:11], max_chunk=4)
    ctrl_s3.override_response = {"Body": truncated_stream, "ContentLength": len(payload)}
    with pytest.raises(OSError, match="Truncated"):
        lake.get_blob(digest)

    corrupt_stream = _ControlledByteStream(b"x" * len(payload), max_chunk=8)
    ctrl_s3.override_response = {"Body": corrupt_stream, "ContentLength": len(payload)}
    with pytest.raises(ValueError, match="SHA-256"):
        lake.get_blob(digest)


def test_dynamo_operational_state_cas_and_budget() -> None:
    """INV-007: DynamoOperationalStateStore enforces conditional CAS and 256 KiB inline ceiling."""
    fake_dynamo = _FakeDynamoStateClient()
    state = DynamoOperationalStateStore(
        "futile_bedrock_state",
        region_name="us-east-1",
        timeout_sec=25,
        client=fake_dynamo,
    )
    assert isinstance(state, OperationalStatePort)
    assert state.timeout_sec == 25
    assert state.get_state("sync", "cursor-a") is None

    with pytest.raises(CasConflictError):
        state.put_state_cas(
            "sync",
            "cursor-a",
            b"bad",
            expected_version=1,
            updated_at_epoch_ms=10,
        )

    rec1 = state.put_state_cas(
        "sync",
        "cursor-a",
        b"cursor:1",
        expected_version=0,
        updated_at_epoch_ms=100,
    )
    assert rec1.version == 1

    with pytest.raises(CasConflictError):
        state.put_state_cas(
            "sync",
            "cursor-a",
            b"dup",
            expected_version=0,
            updated_at_epoch_ms=150,
        )

    spill_uri = f"s3://futile-bedrock-lake/v1/sha256/aa/{compute_sha256_hex(b'spill')}"
    rec2 = state.put_state_cas(
        "sync",
        "cursor-a",
        b"cursor:2",
        expected_version=1,
        updated_at_epoch_ms=200,
        spill_artifact_uri=spill_uri,
    )
    assert rec2.version == 2
    assert state.get_state("sync", "cursor-a") == rec2

    state.put_state_cas(
        "sync",
        "cursor-0",
        b"cursor:0",
        expected_version=0,
        updated_at_epoch_ms=210,
    )
    assert state.list_namespace_keys("sync") == ("cursor-0", "cursor-a")

    with pytest.raises(ValueError):
        state.put_state_cas(
            "sync",
            "too-big",
            b"z" * (MAX_INLINE_STATE_BYTES + 1),
            expected_version=0,
            updated_at_epoch_ms=300,
        )


def test_aws_reconciler_dry_run_vs_apply() -> None:
    """INV-007: execute_aws_reconciliation defaults to dry-run and converges non-destructively."""
    manifest = _sample_west_manifest()
    s3_st = _S3AdminState()
    dyn_st = _DynamoAdminState()
    fake_s3 = _FakeS3AdminClient(s3_st)
    fake_dynamo = _FakeDynamoAdminClient(dyn_st)

    dry_report: AwsReconciliationReport = execute_aws_reconciliation(
        manifest,
        s3_client=fake_s3,
        dynamo_client=fake_dynamo,
    )
    assert dry_report.dry_run is True
    assert dry_report.effective_timeout_sec == 18
    assert dry_report.plan.compliant is False
    assert dry_report.applied_actions == ()
    assert s3_st.mutations == [] and dyn_st.mutations == []

    apply_report = execute_aws_reconciliation(
        manifest,
        apply=True,
        s3_client=fake_s3,
        dynamo_client=fake_dynamo,
    )
    assert apply_report.dry_run is False
    assert apply_report.applied_actions == (
        BedrockActionKind.CREATE_S3_BUCKET,
        BedrockActionKind.ENFORCE_S3_PUBLIC_ACCESS_BLOCK,
        BedrockActionKind.ENABLE_S3_ENCRYPTION,
        BedrockActionKind.ENABLE_S3_VERSIONING,
        BedrockActionKind.CREATE_DYNAMO_TABLE,
    )
    assert all(s3_st.public_access_block.values())

    converged = execute_aws_reconciliation(
        manifest,
        s3_client=fake_s3,
        dynamo_client=fake_dynamo,
    )
    assert converged.plan.compliant is True
    assert converged.applied_actions == ()

    dyn_st.deletion_protection = False
    fix_del_prot = execute_aws_reconciliation(
        manifest,
        apply=True,
        s3_client=fake_s3,
        dynamo_client=fake_dynamo,
    )
    assert fix_del_prot.applied_actions == (BedrockActionKind.ENABLE_DYNAMO_DELETION_PROTECTION,)
    assert dyn_st.deletion_protection is True


def test_aws_reconciler_fail_closed_billing_and_partial_error() -> None:
    """INV-011: Absent BillingModeSummary fails closed; mid-apply faults preserve applied ledger."""
    manifest = _sample_west_manifest()
    omitted_dyn = _FakeDynamoAdminClient(
        _DynamoAdminState(table_exists=True, billing_mode=None, deletion_protection=True)
    )
    obs_rep = execute_aws_reconciliation(
        manifest,
        s3_client=_FakeS3AdminClient(_S3AdminState()),
        dynamo_client=omitted_dyn,
    )
    assert obs_rep.observed.table_exists is True
    assert obs_rep.observed.pay_per_request_active is False

    empty_billing_dyn = _FakeDynamoAdminClient(
        _DynamoAdminState(table_exists=True, billing_mode="", deletion_protection=True)
    )
    obs_empty = execute_aws_reconciliation(
        manifest,
        s3_client=_FakeS3AdminClient(_S3AdminState()),
        dynamo_client=empty_billing_dyn,
    )
    assert obs_empty.observed.pay_per_request_active is False

    fault_s3_state = _S3AdminState(fail_on="put_sse")
    with pytest.raises(BedrockPartialReconcileError) as exc_sse:
        execute_aws_reconciliation(
            manifest,
            apply=True,
            s3_client=_FakeS3AdminClient(fault_s3_state),
            dynamo_client=_FakeDynamoAdminClient(_DynamoAdminState()),
        )
    assert all(fault_s3_state.public_access_block.values())
    assert tuple(step.action for step in exc_sse.value.applied_actions) == (
        BedrockActionKind.CREATE_S3_BUCKET,
        BedrockActionKind.ENFORCE_S3_PUBLIC_ACCESS_BLOCK,
    )
    assert exc_sse.value.failed_action.action == BedrockActionKind.ENABLE_S3_ENCRYPTION

    fault_pab_state = _S3AdminState(fail_on="put_pab")
    with pytest.raises(BedrockPartialReconcileError) as exc_pab:
        execute_aws_reconciliation(
            manifest,
            apply=True,
            s3_client=_FakeS3AdminClient(fault_pab_state),
            dynamo_client=_FakeDynamoAdminClient(_DynamoAdminState()),
        )
    assert tuple(step.action for step in exc_pab.value.applied_actions) == (
        BedrockActionKind.CREATE_S3_BUCKET,
    )
