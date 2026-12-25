"""Closed vault credential-URI parser, CAS/S3 artifact refs, and SHA-256 verification."""

import hashlib
import re
from typing import Annotated, Final, Literal

from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    WIRE_TUPLE_VALIDATOR,
    IdentifierStr,
    NonNegativeInt,
    ShortText,
    jezz_callable,
)
from pydantic import BaseModel, Field

type VaultUriScheme = Literal["keychain", "pass", "op", "env"]
type ArtifactUriScheme = Literal["cas", "s3"]
type Sha256HexStr = Annotated[
    str,
    Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$"),
]
type BoundedBlobBytes = Annotated[bytes, Field(max_length=67_108_864)]

ALLOWED_VAULT_URI_SCHEMES: Final[frozenset[str]] = frozenset({"keychain", "pass", "op", "env"})
_ENV_VAR_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Z_][A-Z0-9_]{0,127}$")
_VAULT_SEG_RE: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z0-9_](?:[A-Za-z0-9_.:@ -]{0,126}[A-Za-z0-9_.:@-])?$"
)
_SHA256_HEX_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")


class CredentialVaultUriRef(BaseModel):
    """Validated credential URI naming an OS keychain, Proton Pass, 1Password, or env entry."""

    model_config = STRICT_FROZEN_CONFIG

    scheme: VaultUriScheme
    segments: Annotated[
        tuple[IdentifierStr, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(min_length=1, max_length=6),
    ]
    uri: ShortText


class ArtifactRef(BaseModel):
    """Content-addressed blob reference backed by local CAS or AWS S3 storage."""

    model_config = STRICT_FROZEN_CONFIG

    scheme: ArtifactUriScheme
    uri: ShortText
    sha256_hex: Sha256HexStr
    size_bytes: NonNegativeInt
    media_type: ShortText = "application/octet-stream"


def _has_control_chars(text: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in text)


def _validate_vault_segments(
    scheme: str,
    segments: tuple[str, ...],
    raw_uri: str,
) -> VaultUriScheme:
    if scheme == "env":
        if len(segments) != 1 or _ENV_VAR_RE.fullmatch(segments[0]) is None:
            msg = f"Invalid env:// credential URI '{raw_uri}'; expected 'env://UPPER_ENV_VAR'."
            raise ValueError(msg)
        return "env"
    if any(_VAULT_SEG_RE.fullmatch(seg) is None for seg in segments):
        msg = f"Credential URI '{raw_uri}' contains unsafe or option-prefixed path segments."
        raise ValueError(msg)
    if scheme == "keychain":
        if len(segments) != 2:
            msg = f"Invalid keychain:// URI '{raw_uri}'; expected 'keychain://<service>/<account>'."
            raise ValueError(msg)
        return "keychain"
    if not (2 <= len(segments) <= 6):
        msg = f"Vault URI '{raw_uri}' requires between 2 and 6 path segments."
        raise ValueError(msg)
    return "pass" if scheme == "pass" else "op"


@jezz_callable
def parse_credential_vault_uri(raw_uri: ShortText) -> CredentialVaultUriRef:
    """Parse and validate a credential URI across closed ``ALLOWED_VAULT_URI_SCHEMES``."""
    if raw_uri != raw_uri.strip() or _has_control_chars(raw_uri):
        msg = "Credential URI must not contain control characters or leading/trailing whitespace."
        raise ValueError(msg)
    if "://" not in raw_uri:
        msg = (
            "Credential URI must declare an explicit 'keychain://', 'pass://', 'op://', "
            "or 'env://' scheme."
        )
        raise ValueError(msg)
    raw_scheme, remainder = raw_uri.split("://", maxsplit=1)
    scheme_low = raw_scheme.lower()
    if scheme_low not in ALLOWED_VAULT_URI_SCHEMES or not remainder or remainder.endswith("/"):
        msg = f"Unsupported or malformed credential URI scheme in '{raw_uri}'."
        raise ValueError(msg)
    raw_parts = tuple(remainder.split("/"))
    if any(not part or part in {".", ".."} for part in raw_parts):
        msg = f"Credential URI '{raw_uri}' contains empty or traversal segments."
        raise ValueError(msg)
    typed_scheme = _validate_vault_segments(scheme_low, raw_parts, raw_uri)
    canonical = f"{typed_scheme}://{'/'.join(raw_parts)}"
    return CredentialVaultUriRef(scheme=typed_scheme, segments=raw_parts, uri=canonical)


@jezz_callable
def compute_sha256_hex(payload: BoundedBlobBytes) -> Sha256HexStr:
    """Compute lowercase 64-char SHA-256 hex digest over ``payload`` bytes."""
    return hashlib.sha256(payload).hexdigest()


@jezz_callable
def verify_content_sha256(payload: BoundedBlobBytes, expected_sha256_hex: ShortText) -> bool:
    """Return True iff ``payload`` hashes to lowercase 64-char ``expected_sha256_hex``."""
    normalized = expected_sha256_hex.strip().lower()
    if _SHA256_HEX_RE.fullmatch(normalized) is None:
        return False
    return hashlib.sha256(payload).hexdigest() == normalized
