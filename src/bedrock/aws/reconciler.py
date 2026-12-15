"""Dry-run-by-default AWS S3 and DynamoDB resource bootstrap reconciler (INV-007, INV-011)."""

from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Annotated, Final, Protocol, TypedDict, runtime_checkable

import boto3
from boto3.session import Config as BotoSessionConfig
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    WIRE_TUPLE_VALIDATOR,
    InstanceGuard,
    ShortText,
    jezz_callable,
)
from pydantic import BaseModel, Field

from bedrock.domain import (
    BedrockActionKind,
    BedrockDriftPlan,
    BedrockManifest,
    BedrockReconcileAction,
    BoundedSdkTimeoutSec,
    ObservedAwsFootprint,
    clamp_timeout_sec,
    plan_bedrock_reconciliation,
)

_ABSENT_S3_CODES: Final[frozenset[str]] = frozenset(
    {
        "404",
        "NoSuchBucket",
        "NotFound",
        "NoSuchPublicAccessBlockConfiguration",
        "ServerSideEncryptionConfigurationNotFoundError",
    }
)
_ABSENT_DYNAMO_CODES: Final[frozenset[str]] = frozenset({"ResourceNotFoundException", "404"})


class S3PublicAccessBlockEnvelope(TypedDict, total=False):
    """Typed S3 ``get_public_access_block`` wire response envelope."""

    PublicAccessBlockConfiguration: Mapping[str, bool]


class S3SseDefaultRule(TypedDict, total=False):
    """Typed S3 default SSE encryption rule entry."""

    ApplyServerSideEncryptionByDefault: Mapping[str, str]


class S3SseConfigBody(TypedDict, total=False):
    """Typed S3 ``ServerSideEncryptionConfiguration`` payload."""

    Rules: Sequence[S3SseDefaultRule]


class S3SseEnvelope(TypedDict, total=False):
    """Typed S3 ``get_bucket_encryption`` wire response envelope."""

    ServerSideEncryptionConfiguration: S3SseConfigBody


class S3VersioningEnvelope(TypedDict, total=False):
    """Typed S3 ``get_bucket_versioning`` wire response envelope."""

    Status: str


class DynamoBillingSummary(TypedDict, total=False):
    """Typed DynamoDB ``BillingModeSummary`` table metadata."""

    BillingMode: str


class DynamoTableBody(TypedDict, total=False):
    """Typed DynamoDB ``Table`` description payload."""

    TableName: str
    BillingModeSummary: DynamoBillingSummary
    DeletionProtectionEnabled: bool


class DynamoDescribeTableEnvelope(TypedDict, total=False):
    """Typed DynamoDB ``describe_table`` wire response envelope."""

    Table: DynamoTableBody


@runtime_checkable
class _AwsErrorCarrier(Protocol):
    response: Mapping[str, Mapping[str, object]]


class _S3AdminClientProto(Protocol):
    def head_bucket(self, *, Bucket: str) -> Mapping[str, str]: ...
    def get_public_access_block(self, *, Bucket: str) -> S3PublicAccessBlockEnvelope: ...
    def get_bucket_encryption(self, *, Bucket: str) -> S3SseEnvelope: ...
    def get_bucket_versioning(self, *, Bucket: str) -> S3VersioningEnvelope: ...
    def create_bucket(self, **kwargs: object) -> Mapping[str, str]: ...

    def put_public_access_block(
        self,
        *,
        Bucket: str,
        PublicAccessBlockConfiguration: Mapping[str, bool],
    ) -> Mapping[str, str]: ...

    def put_bucket_encryption(
        self,
        *,
        Bucket: str,
        ServerSideEncryptionConfiguration: S3SseConfigBody,
    ) -> Mapping[str, str]: ...

    def put_bucket_versioning(
        self,
        *,
        Bucket: str,
        VersioningConfiguration: Mapping[str, str],
    ) -> Mapping[str, str]: ...


class _DynamoAdminClientProto(Protocol):
    def describe_table(self, *, TableName: str) -> DynamoDescribeTableEnvelope: ...
    def create_table(self, **kwargs: object) -> Mapping[str, str]: ...

    def update_table(
        self,
        *,
        TableName: str,
        DeletionProtectionEnabled: bool,
    ) -> Mapping[str, str]: ...


type ReconcileActionLedger = Annotated[
    tuple[BedrockReconcileAction, ...],
    WIRE_TUPLE_VALIDATOR,
    Field(max_length=16),
]


class BedrockPartialReconcileError(RuntimeError):
    """Raised when ``execute_aws_reconciliation(..., apply=True)`` faults mid-convergence."""

    @jezz_callable
    def __init__(
        self,
        message: ShortText,
        *,
        applied_actions: ReconcileActionLedger,
        failed_action: BedrockReconcileAction,
    ) -> None:
        """Initialize partial-apply error preserving the ledger of completed actions."""
        super().__init__(message)
        self.applied_actions: tuple[BedrockReconcileAction, ...] = applied_actions
        self.failed_action: BedrockReconcileAction = failed_action


class AwsReconciliationReport(BaseModel):
    """Immutable report emitted by ``execute_aws_reconciliation`` across dry-run and apply."""

    model_config = STRICT_FROZEN_CONFIG

    dry_run: bool
    observed: ObservedAwsFootprint
    plan: BedrockDriftPlan
    applied_actions: Annotated[
        tuple[BedrockActionKind, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=16),
    ] = ()
    effective_timeout_sec: BoundedSdkTimeoutSec


def _aws_err_code(exc: Exception) -> str:
    if isinstance(exc, _AwsErrorCarrier):
        err = exc.response.get("Error")
        if isinstance(err, Mapping):
            code = err.get("Code")
            return str(code) if code is not None else ""
    return ""


def _build_admin_clients(
    region: str,
    timeout_sec: int,
    s3_override: _S3AdminClientProto | None,
    dynamo_override: _DynamoAdminClientProto | None,
) -> tuple[_S3AdminClientProto, _DynamoAdminClientProto]:
    cfg = BotoSessionConfig(
        connect_timeout=timeout_sec,
        read_timeout=timeout_sec,
        retries={"max_attempts": 3, "mode": "standard"},
    )
    s3_c: _S3AdminClientProto = (
        s3_override
        if s3_override is not None
        else boto3.client("s3", region_name=region, config=cfg)
    )
    dyn_c: _DynamoAdminClientProto = (
        dynamo_override
        if dynamo_override is not None
        else boto3.client("dynamodb", region_name=region, config=cfg)
    )
    return s3_c, dyn_c


def _probe_s3_public_block(s3: _S3AdminClientProto, bucket: str) -> bool:
    try:
        pab = s3.get_public_access_block(Bucket=bucket).get("PublicAccessBlockConfiguration") or {}
    except Exception as exc:
        if _aws_err_code(exc) in _ABSENT_S3_CODES:
            return False
        raise
    required = (
        "BlockPublicAcls",
        "IgnorePublicAcls",
        "BlockPublicPolicy",
        "RestrictPublicBuckets",
    )
    return all(bool(pab.get(flag, False)) for flag in required)


def _probe_s3_encryption(s3: _S3AdminClientProto, bucket: str) -> bool:
    try:
        rules = (
            s3.get_bucket_encryption(Bucket=bucket)
            .get("ServerSideEncryptionConfiguration", {})
            .get("Rules")
            or ()
        )
    except Exception as exc:
        if _aws_err_code(exc) in _ABSENT_S3_CODES:
            return False
        raise
    return any(
        bool((rule.get("ApplyServerSideEncryptionByDefault") or {}).get("SSEAlgorithm"))
        for rule in rules
    )


def _observe_s3_posture(s3: _S3AdminClientProto, bucket: str) -> tuple[bool, bool, bool, bool]:
    try:
        s3.head_bucket(Bucket=bucket)
    except Exception as exc:
        if _aws_err_code(exc) in _ABSENT_S3_CODES:
            return False, False, False, False
        raise
    pab_ok = _probe_s3_public_block(s3, bucket)
    sse_ok = _probe_s3_encryption(s3, bucket)
    ver_status = s3.get_bucket_versioning(Bucket=bucket).get("Status", "")
    return True, pab_ok, sse_ok, ver_status == "Enabled"


def _observe_dynamo_posture(
    dynamo: _DynamoAdminClientProto,
    table_name: str,
) -> tuple[bool, bool, bool]:
    try:
        tbl = dynamo.describe_table(TableName=table_name).get("Table") or {}
    except Exception as exc:
        if _aws_err_code(exc) in _ABSENT_DYNAMO_CODES:
            return False, False, False
        raise
    billing = (tbl.get("BillingModeSummary") or {}).get("BillingMode", "")
    del_prot = bool(tbl.get("DeletionProtectionEnabled", False))
    return True, billing == "PAY_PER_REQUEST", del_prot


def _apply_create_bucket(
    manifest: BedrockManifest,
    s3: _S3AdminClientProto,
    dynamo: _DynamoAdminClientProto,
) -> None:
    _ = dynamo
    if manifest.aws_region == "us-east-1":
        s3.create_bucket(Bucket=manifest.lake.bucket_name)
        return
    s3.create_bucket(
        Bucket=manifest.lake.bucket_name,
        CreateBucketConfiguration={"LocationConstraint": manifest.aws_region},
    )


def _apply_public_access_block(
    manifest: BedrockManifest,
    s3: _S3AdminClientProto,
    dynamo: _DynamoAdminClientProto,
) -> None:
    _ = dynamo
    s3.put_public_access_block(
        Bucket=manifest.lake.bucket_name,
        PublicAccessBlockConfiguration={
            "BlockPublicAcls": True,
            "IgnorePublicAcls": True,
            "BlockPublicPolicy": True,
            "RestrictPublicBuckets": True,
        },
    )


def _apply_s3_encryption(
    manifest: BedrockManifest,
    s3: _S3AdminClientProto,
    dynamo: _DynamoAdminClientProto,
) -> None:
    _ = dynamo
    s3.put_bucket_encryption(
        Bucket=manifest.lake.bucket_name,
        ServerSideEncryptionConfiguration={
            "Rules": [
                {
                    "ApplyServerSideEncryptionByDefault": {
                        "SSEAlgorithm": manifest.lake.sse_algorithm
                    }
                }
            ]
        },
    )


def _apply_s3_versioning(
    manifest: BedrockManifest,
    s3: _S3AdminClientProto,
    dynamo: _DynamoAdminClientProto,
) -> None:
    _ = dynamo
    s3.put_bucket_versioning(
        Bucket=manifest.lake.bucket_name,
        VersioningConfiguration={"Status": "Enabled"},
    )


def _apply_create_dynamo_table(
    manifest: BedrockManifest,
    s3: _S3AdminClientProto,
    dynamo: _DynamoAdminClientProto,
) -> None:
    _ = s3
    dynamo.create_table(
        TableName=manifest.state.table_name,
        AttributeDefinitions=[
            {"AttributeName": "pk", "AttributeType": "S"},
            {"AttributeName": "sk", "AttributeType": "S"},
        ],
        KeySchema=[
            {"AttributeName": "pk", "KeyType": "HASH"},
            {"AttributeName": "sk", "KeyType": "RANGE"},
        ],
        BillingMode="PAY_PER_REQUEST",
        DeletionProtectionEnabled=True,
    )


def _apply_dynamo_deletion_protection(
    manifest: BedrockManifest,
    s3: _S3AdminClientProto,
    dynamo: _DynamoAdminClientProto,
) -> None:
    _ = s3
    dynamo.update_table(
        TableName=manifest.state.table_name,
        DeletionProtectionEnabled=True,
    )


type _ActionHandler = Callable[
    [BedrockManifest, _S3AdminClientProto, _DynamoAdminClientProto], None
]

_ACTION_DISPATCH: Final[Mapping[BedrockActionKind, _ActionHandler]] = MappingProxyType(
    {
        BedrockActionKind.CREATE_S3_BUCKET: _apply_create_bucket,
        BedrockActionKind.ENFORCE_S3_PUBLIC_ACCESS_BLOCK: _apply_public_access_block,
        BedrockActionKind.ENABLE_S3_ENCRYPTION: _apply_s3_encryption,
        BedrockActionKind.ENABLE_S3_VERSIONING: _apply_s3_versioning,
        BedrockActionKind.CREATE_DYNAMO_TABLE: _apply_create_dynamo_table,
        BedrockActionKind.ENABLE_DYNAMO_DELETION_PROTECTION: _apply_dynamo_deletion_protection,
    }
)


def _find_pab_step(
    actions: Sequence[BedrockReconcileAction],
    fallback: BedrockReconcileAction,
) -> BedrockReconcileAction:
    for candidate in actions:
        if candidate.action == BedrockActionKind.ENFORCE_S3_PUBLIC_ACCESS_BLOCK:
            return candidate
    return fallback


def _execute_convergence_plan(
    manifest: BedrockManifest,
    plan: BedrockDriftPlan,
    s3: _S3AdminClientProto,
    dynamo: _DynamoAdminClientProto,
) -> tuple[BedrockActionKind, ...]:
    applied_steps: list[BedrockReconcileAction] = []
    pab_done = False
    for step in plan.actions:
        if step.action == BedrockActionKind.ENFORCE_S3_PUBLIC_ACCESS_BLOCK and pab_done:
            applied_steps.append(step)
            continue
        active = step
        try:
            _ACTION_DISPATCH[step.action](manifest, s3, dynamo)
            applied_steps.append(step)
            if step.action == BedrockActionKind.CREATE_S3_BUCKET:
                active = _find_pab_step(plan.actions, step)
                _apply_public_access_block(manifest, s3, dynamo)
                pab_done = True
        except Exception as exc:
            msg = (
                f"AWS reconciliation failed at '{active.action}' on "
                f"'{active.target_resource}' after {len(applied_steps)} applied step(s): {exc}"
            )
            raise BedrockPartialReconcileError(
                msg[:512],
                applied_actions=tuple(applied_steps),
                failed_action=active,
            ) from exc
    return tuple(item.action for item in applied_steps)


@jezz_callable
def execute_aws_reconciliation(
    manifest: BedrockManifest,
    *,
    apply: bool = False,
    s3_client: Annotated[_S3AdminClientProto, InstanceGuard(object)] | None = None,
    dynamo_client: Annotated[_DynamoAdminClientProto, InstanceGuard(object)] | None = None,
) -> AwsReconciliationReport:
    """Observe AWS posture, compute non-destructive drift plan, and optionally apply."""
    clamped_timeout = clamp_timeout_sec(manifest.timeout_sec)
    s3, dynamo = _build_admin_clients(
        manifest.aws_region,
        clamped_timeout,
        s3_client,
        dynamo_client,
    )
    b_exists, pab_ok, sse_ok, ver_ok = _observe_s3_posture(s3, manifest.lake.bucket_name)
    t_exists, ppr_ok, del_ok = _observe_dynamo_posture(dynamo, manifest.state.table_name)
    observed = ObservedAwsFootprint(
        bucket_exists=b_exists,
        public_access_blocked=pab_ok,
        encryption_enabled=sse_ok,
        versioning_enabled=ver_ok,
        table_exists=t_exists,
        pay_per_request_active=ppr_ok,
        deletion_protection_enabled=del_ok,
    )
    plan = plan_bedrock_reconciliation(manifest, observed)
    if not apply:
        return AwsReconciliationReport(
            dry_run=True,
            observed=observed,
            plan=plan,
            applied_actions=(),
            effective_timeout_sec=clamped_timeout,
        )
    applied = _execute_convergence_plan(manifest, plan, s3, dynamo)
    return AwsReconciliationReport(
        dry_run=False,
        observed=observed,
        plan=plan,
        applied_actions=applied,
        effective_timeout_sec=clamped_timeout,
    )
