"""Z3-proved numeric, byte-span, inline-state, and CAS version kernels for ``bedrock``."""

from typing import Annotated, Final

import icontract
from jezz.guards import NonNegativeInt, jezz_callable
from pydantic import Field

type BoundedSdkTimeoutSec = Annotated[int, Field(ge=1, le=60)]
type BoundedSpillPreviewBytes = Annotated[int, Field(ge=256, le=32_768)]
type BoundedCasVersion = Annotated[int, Field(ge=0, le=1_000_000_000)]
type PositiveCasVersion = Annotated[int, Field(ge=1, le=1_000_000_001)]

MIN_SDK_TIMEOUT_SEC: Final[int] = 1
MAX_SDK_TIMEOUT_SEC: Final[int] = 60
MIN_SPILL_PREVIEW_BYTES: Final[int] = 256
MAX_SPILL_PREVIEW_BYTES: Final[int] = 32_768
MAX_INLINE_STATE_BYTES: Final[int] = 262_144
MAX_CAS_VERSION: Final[int] = 1_000_000_000


@jezz_callable
@icontract.require(lambda timeout_sec: timeout_sec >= 0)
@icontract.ensure(lambda result: 1 <= result <= 60)
def clamp_timeout_sec(timeout_sec: NonNegativeInt) -> BoundedSdkTimeoutSec:
    """Clamp storage SDK connect/read timeout seconds into ``[1, 60]``."""
    if timeout_sec < 1:
        return 1
    if timeout_sec > 60:
        return 60
    return timeout_sec


@jezz_callable
@icontract.require(lambda requested_bytes: requested_bytes >= 0)
@icontract.ensure(lambda result: 256 <= result <= 32_768)
def clamp_spill_preview_bytes(requested_bytes: NonNegativeInt) -> BoundedSpillPreviewBytes:
    """Clamp oversized tool-output spill preview byte length into ``[256, 32_768]``."""
    if requested_bytes < 256:
        return 256
    if requested_bytes > 32_768:
        return 32_768
    return requested_bytes


@jezz_callable
@icontract.require(lambda payload_bytes: payload_bytes >= 0)
@icontract.ensure(lambda payload_bytes, result: result == (payload_bytes <= 262_144))
def fits_inline_state_budget(payload_bytes: NonNegativeInt) -> bool:
    """Return True iff state or Monty CBOR snapshot fits within the 256 KiB inline ceiling."""
    return payload_bytes <= 262_144


@jezz_callable
@icontract.require(lambda start_byte: start_byte >= 0)
@icontract.require(lambda end_byte: end_byte >= 0)
@icontract.require(lambda total_bytes: total_bytes >= 0)
@icontract.ensure(
    lambda start_byte, end_byte, total_bytes, result: (
        result == (start_byte <= end_byte and end_byte <= total_bytes)
    )
)
def is_valid_byte_span(
    start_byte: NonNegativeInt,
    end_byte: NonNegativeInt,
    total_bytes: NonNegativeInt,
) -> bool:
    """Return True iff ``[start_byte, end_byte)`` is a valid sub-span of ``total_bytes``."""
    return start_byte <= end_byte and end_byte <= total_bytes


@jezz_callable
@icontract.require(lambda current_version: 0 <= current_version <= 1_000_000_000)
@icontract.require(lambda expected_version: 0 <= expected_version <= 1_000_000_000)
@icontract.ensure(
    lambda current_version, expected_version, result: (
        result == (current_version == expected_version)
    )
)
def admits_cas_transition(
    current_version: BoundedCasVersion,
    expected_version: BoundedCasVersion,
) -> bool:
    """Return True iff optimistic CAS ``expected_version`` matches ``current_version``."""
    return current_version == expected_version


@jezz_callable
@icontract.require(lambda current_version: 0 <= current_version <= 1_000_000_000)
@icontract.ensure(
    lambda current_version, result: result == current_version + 1 and 1 <= result <= 1_000_000_001
)
def next_cas_version(current_version: BoundedCasVersion) -> PositiveCasVersion:
    """Advance an optimistic CAS sequence counter monotonically by 1."""
    return current_version + 1
