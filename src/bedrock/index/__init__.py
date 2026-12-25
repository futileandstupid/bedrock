"""Public perimeter exports for ``bedrock.index`` LanceDB hybrid retrieval adapter."""

from bedrock.index.lance_store import (
    AwsCredentialsResolverProto,
    Boto3SessionProto,
    FrozenAwsCredentialsProto,
    LanceHybridIndex,
    resolve_s3_storage_options,
)

__all__ = (
    "AwsCredentialsResolverProto",
    "Boto3SessionProto",
    "FrozenAwsCredentialsProto",
    "LanceHybridIndex",
    "resolve_s3_storage_options",
)
