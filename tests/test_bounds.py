"""Property-based and boundary tests for ``bedrock.domain.bounds``."""

from hypothesis import given
from hypothesis import strategies as st

from bedrock.domain import (
    MAX_GRAPH_QUERY_LIMIT,
    MAX_INLINE_STATE_BYTES,
    MIN_GRAPH_QUERY_LIMIT,
    admits_cas_transition,
    clamp_graph_query_limit,
    clamp_spill_preview_bytes,
    clamp_timeout_sec,
    fits_inline_state_budget,
    is_valid_byte_span,
    next_cas_version,
)


def test_clamp_timeout_sec_boundaries() -> None:
    """Verify exact lower, interior, and upper SDK timeout clamping boundaries."""
    assert clamp_timeout_sec(0) == 1
    assert clamp_timeout_sec(1) == 1
    assert clamp_timeout_sec(15) == 15
    assert clamp_timeout_sec(60) == 60
    assert clamp_timeout_sec(120) == 60


def test_clamp_spill_preview_boundaries() -> None:
    """Verify oversized tool-output spill preview clamping into [256, 32_768]."""
    assert clamp_spill_preview_bytes(0) == 256
    assert clamp_spill_preview_bytes(256) == 256
    assert clamp_spill_preview_bytes(4096) == 4096
    assert clamp_spill_preview_bytes(32_768) == 32_768
    assert clamp_spill_preview_bytes(100_000) == 32_768


@given(raw_timeout=st.integers(min_value=0, max_value=10_000))
def test_clamp_timeout_sec_idempotent_and_bounded(raw_timeout: int) -> None:
    """Clamped SDK timeouts remain within [1, 60] and are idempotent under re-clamping."""
    clamped = clamp_timeout_sec(raw_timeout)
    assert 1 <= clamped <= 60
    assert clamp_timeout_sec(clamped) == clamped


@given(
    cur=st.integers(min_value=0, max_value=1_000_000),
    exp=st.integers(min_value=0, max_value=1_000_000),
    start_b=st.integers(min_value=0, max_value=50_000),
    end_b=st.integers(min_value=0, max_value=50_000),
    total_b=st.integers(min_value=0, max_value=50_000),
    size_b=st.integers(min_value=0, max_value=600_000),
)
def test_cas_and_span_z3_invariants(
    cur: int,
    exp: int,
    start_b: int,
    end_b: int,
    total_b: int,
    size_b: int,
) -> None:
    """Verify CAS transition admission, monotonic next version, inline ceiling, and byte spans."""
    assert admits_cas_transition(cur, exp) is (cur == exp)
    assert next_cas_version(cur) == cur + 1
    assert fits_inline_state_budget(size_b) is (size_b <= MAX_INLINE_STATE_BYTES)
    assert is_valid_byte_span(start_b, end_b, total_b) is (start_b <= end_b and end_b <= total_b)


def test_clamp_graph_query_limit_boundaries() -> None:
    """INV-BDK-GRAPH-004: Verify exact lower, interior, and upper graph query clamping limits."""
    assert MIN_GRAPH_QUERY_LIMIT == 1
    assert MAX_GRAPH_QUERY_LIMIT == 500
    assert clamp_graph_query_limit(-25) == 1
    assert clamp_graph_query_limit(0) == 1
    assert clamp_graph_query_limit(1) == 1
    assert clamp_graph_query_limit(100) == 100
    assert clamp_graph_query_limit(500) == 500
    assert clamp_graph_query_limit(5_000) == 500


@given(raw_limit=st.integers(min_value=-10_000, max_value=10_000))
def test_clamp_graph_query_limit_idempotent_and_bounded(raw_limit: int) -> None:
    """INV-BDK-GRAPH-004: Clamped graph query limits stay within [1, 500] and are idempotent."""
    clamped = clamp_graph_query_limit(raw_limit)
    assert 1 <= clamped <= 500
    assert clamp_graph_query_limit(clamped) == clamped
