"""Boto3-backed AWS S3 ``ArtifactLakePort`` enforcing clamped timeouts and SHA-256 (INV-007)."""

import base64
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Final, Protocol, TypedDict, runtime_checkable

import boto3
from boto3.session import Config as BotoSessionConfig
from jezz.guards import (
    BoundedText,
    BudgetExceededError,
    IdentifierStr,
    InstanceGuard,
    LoopBudget,
    PositiveInt,
    ShortText,
    jezz_callable,
)

from bedrock.domain import (
    ArtifactRef,
    ArtifactWriteReceipt,
    AwsRegionStr,
    BoundedBlobBytes,
    BoundedSdkTimeoutSec,
    BoundedSpillPreviewBytes,
    S3BucketNameStr,
    Sha256HexStr,
    SseAlgorithm,
    ToolOutputSpillReceipt,
    clamp_spill_preview_bytes,
    clamp_timeout_sec,
    compute_sha256_hex,
    verify_content_sha256,
)

_MAX_S3_BLOB_BYTES: Final[int] = 67_108_864
_S3_STREAM_CHUNK_BYTES: Final[int] = 1_048_576
_NOT_FOUND_CODES: Final[frozenset[str]] = frozenset({"404", "NoSuchKey", "NotFound"})


@runtime_checkable
class BoundedByteStream(Protocol):
    """Readable S3 response body stream supporting bounded byte reads."""

    @jezz_callable
    def read(self, amt: PositiveInt) -> BoundedBlobBytes:
        """Read at most ``amt`` bytes from the response body stream."""
        ...


class S3HeadObjectEnvelope(TypedDict, total=False):
    """Typed S3 ``head_object`` wire response fields consumed by ``S3ArtifactLake``."""

    ContentLength: int
    ContentType: str
    ChecksumSHA256: str
    Metadata: Mapping[str, str]


class S3GetObjectEnvelope(TypedDict, total=False):
    """Typed S3 ``get_object`` wire response fields consumed by ``S3ArtifactLake``."""

    Body: BoundedByteStream
    ContentLength: int
    ContentType: str
    ChecksumSHA256: str
    Metadata: Mapping[str, str]


@runtime_checkable
class _AwsErrorCarrier(Protocol):
    response: Mapping[str, Mapping[str, object]]


class _S3ObjectClientProto(Protocol):
    def put_object(self, **kwargs: object) -> Mapping[str, str]: ...

    def get_object(self, *, Bucket: str, Key: str) -> S3GetObjectEnvelope: ...

    def head_object(self, *, Bucket: str, Key: str) -> S3HeadObjectEnvelope: ...


@dataclass(frozen=True)
class _S3LakeConfig:
    bucket_name: str
    key_prefix: str
    sse_algorithm: SseAlgorithm
    timeout_sec: int


def _aws_error_code(exc: Exception) -> str:
    if isinstance(exc, _AwsErrorCarrier):
        err = exc.response.get("Error")
        if isinstance(err, Mapping):
            code = err.get("Code")
            return str(code) if code is not None else ""
    return ""


def _build_default_s3_client(region_name: str, timeout_sec: int) -> _S3ObjectClientProto:
    cfg = BotoSessionConfig(
        connect_timeout=timeout_sec,
        read_timeout=timeout_sec,
        retries={"max_attempts": 3, "mode": "standard"},
    )
    client: _S3ObjectClientProto = boto3.client("s3", region_name=region_name, config=cfg)
    return client


def _sha256_hex_to_b64(sha256_hex: str) -> str:
    return base64.b64encode(bytes.fromhex(sha256_hex)).decode("ascii")


def _verify_head_checksum(
    envelope: S3HeadObjectEnvelope,
    expected_sha256_hex: str,
) -> None:
    meta = envelope.get("Metadata") or {}
    meta_sha = meta.get("sha256", "").strip().lower()
    if meta_sha and meta_sha != expected_sha256_hex:
        msg = f"S3 object metadata SHA-256 mismatch for '{expected_sha256_hex}'."
        raise ValueError(msg)
    b64_chk = envelope.get("ChecksumSHA256", "").strip()
    if b64_chk and b64_chk != _sha256_hex_to_b64(expected_sha256_hex):
        msg = f"S3 ChecksumSHA256 header mismatch for '{expected_sha256_hex}'."
        raise ValueError(msg)


def _validate_declared_content_length(raw_length: int | None, key: str) -> int | None:
    if raw_length is None:
        return None
    if raw_length < 0:
        msg = f"S3 object '{key}' declared negative ContentLength ({raw_length})."
        raise OSError(msg)
    if raw_length > _MAX_S3_BLOB_BYTES:
        msg = (
            f"S3 object '{key}' declared ContentLength ({raw_length}) "
            f"exceeding {_MAX_S3_BLOB_BYTES}-byte ceiling."
        )
        raise BudgetExceededError(msg)
    return raw_length


def _read_bounded_s3_stream(
    body: BoundedByteStream,
    key: str,
    expected_length: int | None = None,
) -> bytes:
    chunks: list[bytes] = []
    total_read = 0
    budget = LoopBudget(max_steps=_MAX_S3_BLOB_BYTES + 2)
    while True:
        budget.tick()
        read_amt = min(_S3_STREAM_CHUNK_BYTES, (_MAX_S3_BLOB_BYTES + 1) - total_read)
        chunk = body.read(read_amt)
        if not chunk:
            break
        chunks.append(chunk)
        total_read += len(chunk)
        if total_read > _MAX_S3_BLOB_BYTES:
            msg = f"S3 object '{key}' exceeds {_MAX_S3_BLOB_BYTES}-byte ceiling."
            raise BudgetExceededError(msg)
    raw = b"".join(chunks)
    if expected_length is not None and len(raw) != expected_length:
        msg = (
            f"Truncated S3 object stream for '{key}': "
            f"read {len(raw)} of {expected_length} declared bytes."
        )
        raise OSError(msg)
    return raw


class S3ArtifactLake:
    """Content-addressed AWS S3 ``ArtifactLakePort`` with clamped timeouts and SHA-256 checks."""

    @jezz_callable
    def __init__(
        self,
        bucket_name: S3BucketNameStr,
        *,
        key_prefix: IdentifierStr = "bedrock",
        region_name: AwsRegionStr = "us-east-1",
        timeout_sec: BoundedSdkTimeoutSec = 15,
        sse_algorithm: SseAlgorithm = "AES256",
        client: Annotated[_S3ObjectClientProto, InstanceGuard(object)] | None = None,
    ) -> None:
        """Initialize S3 artifact-lake adapter with clamped SDK connect/read timeouts."""
        clamped = clamp_timeout_sec(timeout_sec)
        self._cfg: _S3LakeConfig = _S3LakeConfig(
            bucket_name=bucket_name,
            key_prefix=key_prefix.strip("/") or "bedrock",
            sse_algorithm=sse_algorithm,
            timeout_sec=clamped,
        )
        self._client: _S3ObjectClientProto = (
            client if client is not None else _build_default_s3_client(region_name, clamped)
        )

    @property
    def timeout_sec(self) -> int:
        """Return the clamped SDK connect/read timeout in seconds."""
        return self._cfg.timeout_sec

    def _key_and_uri(self, sha256_hex: str) -> tuple[str, str]:
        obj_key = f"{self._cfg.key_prefix}/sha256/{sha256_hex[:2]}/{sha256_hex}"
        return obj_key, f"s3://{self._cfg.bucket_name}/{obj_key}"

    @jezz_callable
    def put_blob(
        self,
        payload: BoundedBlobBytes,
        *,
        media_type: ShortText = "application/octet-stream",
    ) -> ArtifactWriteReceipt:
        """Persist ``payload`` to S3 with ``ChecksumSHA256`` and SSE, deduplicating repeats."""
        digest = compute_sha256_hex(payload)
        obj_key, uri = self._key_and_uri(digest)
        if self.head_blob(digest) is not None:
            return ArtifactWriteReceipt(
                artifact_uri=uri,
                sha256_hex=digest,
                size_bytes=len(payload),
                media_type=media_type,
                deduplicated=True,
            )
        self._client.put_object(
            Bucket=self._cfg.bucket_name,
            Key=obj_key,
            Body=payload,
            ContentType=media_type,
            ChecksumSHA256=_sha256_hex_to_b64(digest),
            ServerSideEncryption=self._cfg.sse_algorithm,
            Metadata={"sha256": digest},
        )
        return ArtifactWriteReceipt(
            artifact_uri=uri,
            sha256_hex=digest,
            size_bytes=len(payload),
            media_type=media_type,
            deduplicated=False,
        )

    @jezz_callable
    def get_blob(self, sha256_hex: Sha256HexStr) -> BoundedBlobBytes:
        """Download and verify S3 object bytes matching ``sha256_hex`` (INV-007, INV-012)."""
        obj_key, _ = self._key_and_uri(sha256_hex)
        try:
            resp = self._client.get_object(Bucket=self._cfg.bucket_name, Key=obj_key)
        except Exception as exc:
            if _aws_error_code(exc) in _NOT_FOUND_CODES:
                msg = f"S3 artifact '{sha256_hex}' not found in bucket '{self._cfg.bucket_name}'."
                raise FileNotFoundError(msg) from exc
            raise
        declared_len = _validate_declared_content_length(resp.get("ContentLength"), obj_key)
        body = resp.get("Body")
        if body is None:
            msg = f"S3 get_object response for '{sha256_hex}' omitted Body stream."
            raise ValueError(msg)
        raw = _read_bounded_s3_stream(body, obj_key, expected_length=declared_len)
        if not verify_content_sha256(raw, sha256_hex):
            msg = f"SHA-256 integrity mismatch reading S3 blob '{sha256_hex}'."
            raise ValueError(msg)
        return raw

    @jezz_callable
    def head_blob(self, sha256_hex: Sha256HexStr) -> ArtifactRef | None:
        """Inspect S3 object metadata and checksum for ``sha256_hex``, or ``None`` if absent."""
        obj_key, uri = self._key_and_uri(sha256_hex)
        try:
            resp = self._client.head_object(Bucket=self._cfg.bucket_name, Key=obj_key)
        except Exception as exc:
            if _aws_error_code(exc) in _NOT_FOUND_CODES:
                return None
            raise
        _verify_head_checksum(resp, sha256_hex)
        return ArtifactRef(
            scheme="s3",
            uri=uri,
            sha256_hex=sha256_hex,
            size_bytes=int(resp.get("ContentLength", 0)),
            media_type=str(resp.get("ContentType", "application/octet-stream")),
        )

    @jezz_callable
    def spill_tool_output(
        self,
        raw_text: BoundedText,
        *,
        preview_bytes: BoundedSpillPreviewBytes = 4096,
    ) -> ToolOutputSpillReceipt:
        """Persist oversized tool output to S3 and return a clamped UTF-8 preview receipt."""
        clamped = clamp_spill_preview_bytes(preview_bytes)
        encoded = raw_text.encode("utf-8")
        receipt = self.put_blob(encoded, media_type="text/plain; charset=utf-8")
        preview = encoded[:clamped].decode("utf-8", errors="ignore")
        return ToolOutputSpillReceipt(
            artifact_uri=receipt.artifact_uri,
            sha256_hex=receipt.sha256_hex,
            total_bytes=len(encoded),
            preview_text=preview,
            truncated=len(encoded) > clamped,
        )
