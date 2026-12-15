"""Confined ``ContainedPath`` content-addressed filesystem artifact lake (INV-005, INV-010)."""

import os
import secrets
from typing import Final

from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    BoundedText,
    BudgetExceededError,
    ContainedPath,
    NonNegativeInt,
    ShortText,
    jezz_callable,
    read_bounded_text,
)
from pydantic import BaseModel, ValidationError

from bedrock.domain import (
    ArtifactRef,
    ArtifactWriteReceipt,
    BoundedBlobBytes,
    BoundedSpillPreviewBytes,
    Sha256HexStr,
    ToolOutputSpillReceipt,
    clamp_spill_preview_bytes,
    compute_sha256_hex,
    verify_content_sha256,
)

_MAX_CAS_BLOB_BYTES: Final[int] = 67_108_864
_MAX_SIDECAR_BYTES: Final[int] = 16_384


class _CasSidecarMeta(BaseModel):
    """Frozen metadata sidecar persisted alongside each content-addressed CAS blob."""

    model_config = STRICT_FROZEN_CONFIG

    sha256_hex: Sha256HexStr
    size_bytes: NonNegativeInt
    media_type: ShortText


def _read_bounded_blob(target: ContainedPath, max_bytes: int = _MAX_CAS_BLOB_BYTES) -> bytes:
    with target.resolved_path.open("rb") as fh:
        raw = fh.read(max_bytes + 1)
    if len(raw) > max_bytes:
        msg = f"CAS blob '{target.relative_posix}' exceeds {max_bytes}-byte read ceiling."
        raise BudgetExceededError(msg)
    return raw


def _write_contained_bytes(target: ContainedPath, payload: bytes) -> None:
    parent_dir = target.resolved_path.parent
    parent_dir.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{target.resolved_path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    tmp_cp = ContainedPath.from_parts(parent_dir, tmp_name)
    replaced = False
    try:
        with tmp_cp.resolved_path.open("wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_cp.resolved_path, target.resolved_path)
        replaced = True
    finally:
        if not replaced:
            tmp_cp.resolved_path.unlink(missing_ok=True)


def _is_intact_cas_blob(blob_cp: ContainedPath, expected_sha256: str) -> bool:
    if not blob_cp.resolved_path.is_file():
        return False
    try:
        existing = _read_bounded_blob(blob_cp)
    except BudgetExceededError:
        return False
    return verify_content_sha256(existing, expected_sha256)


def _is_intact_cas_sidecar(
    meta_cp: ContainedPath,
    expected_sha256: str,
    expected_size: int,
) -> bool:
    if not meta_cp.resolved_path.is_file():
        return False
    try:
        parsed = _CasSidecarMeta.model_validate_json(
            read_bounded_text(meta_cp, max_bytes=_MAX_SIDECAR_BYTES)
        )
    except ValidationError, ValueError, BudgetExceededError:
        return False
    return parsed.sha256_hex == expected_sha256 and parsed.size_bytes == expected_size


class LocalCasArtifactLake:
    """Offline-capable content-addressed ``ArtifactLakePort`` confined to a ``ContainedPath``."""

    @jezz_callable
    def __init__(self, root_dir: ContainedPath) -> None:
        """Initialize the local CAS lake directory structure under ``root_dir``."""
        self._root_dir: ContainedPath = root_dir
        self._root_dir.resolved_path.mkdir(parents=True, exist_ok=True)

    def _blob_target(self, sha256_hex: str) -> ContainedPath:
        return ContainedPath.from_parts(
            self._root_dir.resolved_path,
            f"sha256/{sha256_hex[:2]}/{sha256_hex}.blob",
        )

    def _meta_target(self, sha256_hex: str) -> ContainedPath:
        return ContainedPath.from_parts(
            self._root_dir.resolved_path,
            f"sha256/{sha256_hex[:2]}/{sha256_hex}.meta.json",
        )

    @jezz_callable
    def put_blob(
        self,
        payload: BoundedBlobBytes,
        *,
        media_type: ShortText = "application/octet-stream",
    ) -> ArtifactWriteReceipt:
        """Persist ``payload`` atomically under SHA-256, self-healing corrupted blobs/sidecars."""
        digest = compute_sha256_hex(payload)
        uri = f"cas://sha256/{digest}"
        blob_cp = self._blob_target(digest)
        meta_cp = self._meta_target(digest)
        sidecar_bytes = (
            _CasSidecarMeta(
                sha256_hex=digest,
                size_bytes=len(payload),
                media_type=media_type,
            )
            .model_dump_json()
            .encode("utf-8")
        )
        if _is_intact_cas_blob(blob_cp, digest):
            if not _is_intact_cas_sidecar(meta_cp, digest, len(payload)):
                _write_contained_bytes(meta_cp, sidecar_bytes)
            return ArtifactWriteReceipt(
                artifact_uri=uri,
                sha256_hex=digest,
                size_bytes=len(payload),
                media_type=media_type,
                deduplicated=True,
            )
        _write_contained_bytes(blob_cp, payload)
        _write_contained_bytes(meta_cp, sidecar_bytes)
        return ArtifactWriteReceipt(
            artifact_uri=uri,
            sha256_hex=digest,
            size_bytes=len(payload),
            media_type=media_type,
            deduplicated=False,
        )

    @jezz_callable
    def get_blob(self, sha256_hex: Sha256HexStr) -> BoundedBlobBytes:
        """Read and verify CAS blob bytes matching ``sha256_hex`` (INV-005, INV-010)."""
        blob_cp = self._blob_target(sha256_hex)
        if not blob_cp.resolved_path.is_file():
            msg = f"CAS blob '{sha256_hex}' not found in local lake."
            raise FileNotFoundError(msg)
        raw = _read_bounded_blob(blob_cp)
        if not verify_content_sha256(raw, sha256_hex):
            msg = f"SHA-256 integrity mismatch reading CAS blob '{sha256_hex}'."
            raise ValueError(msg)
        return raw

    @jezz_callable
    def head_blob(self, sha256_hex: Sha256HexStr) -> ArtifactRef | None:
        """Inspect verified ``ArtifactRef`` metadata if ``sha256_hex`` exists, else ``None``."""
        blob_cp = self._blob_target(sha256_hex)
        if not blob_cp.resolved_path.is_file():
            return None
        raw = _read_bounded_blob(blob_cp)
        if not verify_content_sha256(raw, sha256_hex):
            msg = f"SHA-256 integrity mismatch inspecting CAS blob '{sha256_hex}'."
            raise ValueError(msg)
        meta_cp = self._meta_target(sha256_hex)
        media_type = (
            _CasSidecarMeta.model_validate_json(
                read_bounded_text(meta_cp, max_bytes=_MAX_SIDECAR_BYTES)
            ).media_type
            if meta_cp.resolved_path.is_file()
            else "application/octet-stream"
        )
        return ArtifactRef(
            scheme="cas",
            uri=f"cas://sha256/{sha256_hex}",
            sha256_hex=sha256_hex,
            size_bytes=len(raw),
            media_type=media_type,
        )

    @jezz_callable
    def spill_tool_output(
        self,
        raw_text: BoundedText,
        *,
        preview_bytes: BoundedSpillPreviewBytes = 4096,
    ) -> ToolOutputSpillReceipt:
        """Persist oversized tool output into CAS and return a clamped UTF-8 preview slice."""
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
