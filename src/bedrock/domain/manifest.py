"""Declarative TOML operator manifest and dry-run AWS drift planner (INV-STG2-004)."""

import re
import tomllib
from enum import StrEnum
from typing import Annotated, Final, Literal

from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    WIRE_TUPLE_VALIDATOR,
    BoundedText,
    ContainedPath,
    IdentifierStr,
    NonNegativeInt,
    ShortText,
    jezz_callable,
    read_bounded_text,
)
from pydantic import BaseModel, Field

from bedrock.domain.bounds import BoundedSdkTimeoutSec
from bedrock.domain.uris import parse_credential_vault_uri

type AwsRegionStr = Annotated[
    str,
    Field(min_length=4, max_length=32, pattern=r"^[a-z]{2}(?:-[a-z]+)+-[0-9]{1,2}$"),
]
type S3BucketNameStr = Annotated[
    str,
    Field(min_length=3, max_length=63, pattern=r"^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$"),
]
type DynamoTableNameStr = Annotated[
    str,
    Field(min_length=3, max_length=255, pattern=r"^[A-Za-z0-9_.-]{3,255}$"),
]
type SseAlgorithm = Literal["AES256", "aws:kms"]

_IPV4_BUCKET_RE: Final[re.Pattern[str]] = re.compile(r"^(?:[0-9]{1,3}\.){3}[0-9]{1,3}$")


class BedrockActionKind(StrEnum):
    """Non-destructive resource convergence action planned by ``plan_bedrock_reconciliation``."""

    CREATE_S3_BUCKET = "create_s3_bucket"
    ENFORCE_S3_PUBLIC_ACCESS_BLOCK = "enforce_s3_public_access_block"
    ENABLE_S3_ENCRYPTION = "enable_s3_encryption"
    ENABLE_S3_VERSIONING = "enable_s3_versioning"
    CREATE_DYNAMO_TABLE = "create_dynamo_table"
    ENABLE_DYNAMO_DELETION_PROTECTION = "enable_dynamo_deletion_protection"


class S3BucketPolicySpec(BaseModel):
    """Desired S3 artifact-lake bucket posture enforcing public-access block and encryption."""

    model_config = STRICT_FROZEN_CONFIG

    bucket_name: S3BucketNameStr
    key_prefix: IdentifierStr = "bedrock"
    enforce_public_access_block: Literal[True] = True
    enforce_versioning: bool = True
    sse_algorithm: SseAlgorithm = "AES256"


class DynamoTablePolicySpec(BaseModel):
    """Desired DynamoDB single-table operational state posture."""

    model_config = STRICT_FROZEN_CONFIG

    table_name: DynamoTableNameStr
    billing_mode: Literal["PAY_PER_REQUEST"] = "PAY_PER_REQUEST"
    deletion_protection: Literal[True] = True


class LanceIndexPolicySpec(BaseModel):
    """Desired LanceDB local NVMe or s3:// hybrid retrieval index location."""

    model_config = STRICT_FROZEN_CONFIG

    storage_uri: ShortText
    table_name: IdentifierStr = "passages"


class BedrockManifest(BaseModel):
    """Operator-supplied TOML manifest declaring AWS and local storage bindings."""

    model_config = STRICT_FROZEN_CONFIG

    schema_version: Literal["1.0"] = "1.0"
    aws_region: AwsRegionStr
    timeout_sec: BoundedSdkTimeoutSec = 15
    credentials_uri: ShortText = ""
    lake: S3BucketPolicySpec
    state: DynamoTablePolicySpec
    index: LanceIndexPolicySpec


class ObservedAwsFootprint(BaseModel):
    """Read-only observation of live AWS S3 bucket and DynamoDB table posture."""

    model_config = STRICT_FROZEN_CONFIG

    bucket_exists: bool = False
    public_access_blocked: bool = False
    encryption_enabled: bool = False
    versioning_enabled: bool = False
    table_exists: bool = False
    pay_per_request_active: bool = False
    deletion_protection_enabled: bool = False


class BedrockReconcileAction(BaseModel):
    """Single idempotent non-destructive convergence step planned for AWS resources."""

    model_config = STRICT_FROZEN_CONFIG

    target_resource: ShortText
    action: BedrockActionKind
    summary: ShortText


class BedrockDriftPlan(BaseModel):
    """Immutable dry-run reconciliation report across S3 lake and DynamoDB state resources."""

    model_config = STRICT_FROZEN_CONFIG

    compliant: bool
    action_count: NonNegativeInt
    actions: Annotated[
        tuple[BedrockReconcileAction, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=16),
    ] = ()


def _plan_s3_actions(
    lake: S3BucketPolicySpec,
    obs: ObservedAwsFootprint,
) -> list[BedrockReconcileAction]:
    actions: list[BedrockReconcileAction] = []
    b_name = lake.bucket_name
    if not obs.bucket_exists:
        actions.append(
            BedrockReconcileAction(
                target_resource=b_name,
                action=BedrockActionKind.CREATE_S3_BUCKET,
                summary=f"Create S3 artifact-lake bucket '{b_name}'.",
            )
        )
    if not obs.public_access_blocked:
        actions.append(
            BedrockReconcileAction(
                target_resource=b_name,
                action=BedrockActionKind.ENFORCE_S3_PUBLIC_ACCESS_BLOCK,
                summary=f"Enforce all four S3 PublicAccessBlock guards on '{b_name}'.",
            )
        )
    if not obs.encryption_enabled:
        actions.append(
            BedrockReconcileAction(
                target_resource=b_name,
                action=BedrockActionKind.ENABLE_S3_ENCRYPTION,
                summary=f"Enable default {lake.sse_algorithm} SSE encryption on '{b_name}'.",
            )
        )
    if lake.enforce_versioning and not obs.versioning_enabled:
        actions.append(
            BedrockReconcileAction(
                target_resource=b_name,
                action=BedrockActionKind.ENABLE_S3_VERSIONING,
                summary=f"Enable object versioning on '{b_name}'.",
            )
        )
    return actions


def _plan_dynamo_actions(
    state: DynamoTablePolicySpec,
    obs: ObservedAwsFootprint,
) -> list[BedrockReconcileAction]:
    actions: list[BedrockReconcileAction] = []
    t_name = state.table_name
    if not obs.table_exists:
        actions.append(
            BedrockReconcileAction(
                target_resource=t_name,
                action=BedrockActionKind.CREATE_DYNAMO_TABLE,
                summary=f"Create PAY_PER_REQUEST DynamoDB operational state table '{t_name}'.",
            )
        )
    elif not obs.deletion_protection_enabled:
        actions.append(
            BedrockReconcileAction(
                target_resource=t_name,
                action=BedrockActionKind.ENABLE_DYNAMO_DELETION_PROTECTION,
                summary=f"Enable DynamoDB DeletionProtectionEnabled on '{t_name}'.",
            )
        )
    return actions


@jezz_callable
def parse_bedrock_manifest_toml(raw_toml: BoundedText) -> BedrockManifest:
    """Parse and validate an operator ``bedrock.toml`` manifest string."""
    parsed = tomllib.loads(raw_toml)
    manifest = BedrockManifest.model_validate(parsed)
    bucket = manifest.lake.bucket_name
    if ".." in bucket or _IPV4_BUCKET_RE.fullmatch(bucket) is not None:
        msg = f"S3 bucket_name '{bucket}' must not be formatted as an IPv4 address or contain '..'."
        raise ValueError(msg)
    if manifest.credentials_uri.strip():
        parse_credential_vault_uri(manifest.credentials_uri)
    return manifest


@jezz_callable
def load_bedrock_manifest(manifest_path: ContainedPath) -> BedrockManifest:
    """Load and validate an operator ``bedrock.toml`` manifest from a ``ContainedPath``."""
    return parse_bedrock_manifest_toml(read_bounded_text(manifest_path, max_bytes=262_144))


@jezz_callable
def plan_bedrock_reconciliation(
    manifest: BedrockManifest,
    observed: ObservedAwsFootprint,
) -> BedrockDriftPlan:
    """Compute a deterministic non-destructive AWS convergence plan (INV-STG2-004)."""
    planned = tuple(
        (
            *_plan_s3_actions(manifest.lake, observed),
            *_plan_dynamo_actions(manifest.state, observed),
        )
    )
    return BedrockDriftPlan(
        compliant=len(planned) == 0,
        action_count=len(planned),
        actions=planned,
    )
