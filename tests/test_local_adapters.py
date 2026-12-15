"""Contract, corruption, atomic-write, and Hypothesis tests for ``bedrock.local`` adapters."""

import os
import tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from jezz.guards import ContainedPath

from bedrock.domain import (
    MAX_INLINE_STATE_BYTES,
    ArtifactLakePort,
    CasConflictError,
    OperationalStatePort,
    compute_sha256_hex,
)
from bedrock.local import LocalCasArtifactLake, LocalSqliteStateStore


def test_local_cas_lake_roundtrip_and_spill(tmp_path: Path) -> None:
    """INV-005: LocalCasArtifactLake enforces SHA-256 verification, deduplication, and spills."""
    lake_root = ContainedPath.from_parts(tmp_path, "cas_lake")
    lake = LocalCasArtifactLake(lake_root)
    assert isinstance(lake, ArtifactLakePort)

    payload = b"monty-checkpoint-cbor-frame-v1"
    digest = compute_sha256_hex(payload)
    assert lake.head_blob(digest) is None

    first = lake.put_blob(payload, media_type="application/cbor")
    assert first.sha256_hex == digest
    assert first.artifact_uri == f"cas://sha256/{digest}"
    assert first.size_bytes == len(payload)
    assert first.media_type == "application/cbor"
    assert first.deduplicated is False

    second = lake.put_blob(payload, media_type="application/cbor")
    assert second.deduplicated is True
    assert lake.get_blob(digest) == payload

    ref = lake.head_blob(digest)
    assert ref is not None
    assert ref.scheme == "cas"
    assert ref.sha256_hex == digest
    assert ref.size_bytes == len(payload)
    assert ref.media_type == "application/cbor"

    missing_digest = compute_sha256_hex(b"absent-blob")
    with pytest.raises(FileNotFoundError, match="not found"):
        lake.get_blob(missing_digest)

    oversized_text = "alpha-" * 120
    spill = lake.spill_tool_output(oversized_text, preview_bytes=256)
    assert spill.truncated is True
    assert spill.total_bytes == len(oversized_text.encode("utf-8"))
    assert len(spill.preview_text.encode("utf-8")) <= 256
    assert lake.get_blob(spill.sha256_hex).decode("utf-8") == oversized_text

    short_spill = lake.spill_tool_output("compact-output", preview_bytes=512)
    assert short_spill.truncated is False
    assert short_spill.preview_text == "compact-output"


def test_local_cas_lake_detects_bitrot_on_read_and_write(tmp_path: Path) -> None:
    """INV-005/INV-010: Corrupted blobs fail closed on get/head and self-heal on put_blob."""
    lake_root = ContainedPath.from_parts(tmp_path, "cas_corrupt")
    lake = LocalCasArtifactLake(lake_root)
    original = b"immutable-research-snapshot"
    receipt = lake.put_blob(original)

    corrupted_file = ContainedPath.from_parts(
        lake_root.resolved_path,
        f"sha256/{receipt.sha256_hex[:2]}/{receipt.sha256_hex}.blob",
    )
    corrupted_file.resolved_path.write_bytes(b"corrupted-disk-bytes")

    with pytest.raises(ValueError, match="SHA-256"):
        lake.get_blob(receipt.sha256_hex)
    with pytest.raises(ValueError, match="SHA-256"):
        lake.head_blob(receipt.sha256_hex)

    healed = lake.put_blob(original)
    assert healed.deduplicated is False
    assert lake.get_blob(receipt.sha256_hex) == original


def _assert_fsync_fault_cleans_temp_siblings(
    lake: LocalCasArtifactLake,
    lake_root: ContainedPath,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fault_payload = b"interrupted-disk-full-blob"
    fault_digest = compute_sha256_hex(fault_payload)

    def _fail_fsync(_fd: int) -> None:
        msg = "simulated fsync I/O failure"
        raise OSError(msg)

    monkeypatch.setattr(os, "fsync", _fail_fsync)
    with pytest.raises(OSError, match="simulated fsync"):
        lake.put_blob(fault_payload)

    shard = ContainedPath.from_parts(lake_root.resolved_path, f"sha256/{fault_digest[:2]}")
    leftover_tmps = [p.name for p in shard.resolved_path.iterdir() if p.name.endswith(".tmp")]
    assert leftover_tmps == []
    assert lake.head_blob(fault_digest) is None


def test_local_cas_atomic_write_and_self_healing_put(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-010: Atomic sibling temp+fsync+replace writes repair truncated blobs and sidecars."""
    lake_root = ContainedPath.from_parts(tmp_path, "cas_atomic")
    lake = LocalCasArtifactLake(lake_root)
    payload = b"self-healing-content-addressed-frame"
    digest = compute_sha256_hex(payload)

    blob_cp = ContainedPath.from_parts(
        lake_root.resolved_path,
        f"sha256/{digest[:2]}/{digest}.blob",
    )
    meta_cp = ContainedPath.from_parts(
        lake_root.resolved_path,
        f"sha256/{digest[:2]}/{digest}.meta.json",
    )
    blob_cp.resolved_path.parent.mkdir(parents=True, exist_ok=True)
    blob_cp.resolved_path.write_bytes(b"truncated-partial")

    with pytest.raises(ValueError, match="SHA-256"):
        lake.get_blob(digest)
    repaired = lake.put_blob(payload, media_type="application/cbor")
    assert repaired.deduplicated is False
    assert lake.get_blob(digest) == payload
    assert meta_cp.resolved_path.is_file()

    meta_cp.resolved_path.unlink()
    dedup_repaired = lake.put_blob(payload, media_type="application/cbor")
    assert dedup_repaired.deduplicated is True
    assert meta_cp.resolved_path.is_file()
    head_ref = lake.head_blob(digest)
    assert head_ref is not None and head_ref.media_type == "application/cbor"

    _assert_fsync_fault_cleans_temp_siblings(lake, lake_root, monkeypatch)


def test_local_sqlite_detects_tampered_payload_digest(tmp_path: Path) -> None:
    """Tampered SQLite operational_state payload bytes fail closed on get_state."""
    import contextlib
    import sqlite3

    db_file = ContainedPath.from_parts(tmp_path, "tamper.sqlite3")
    store = LocalSqliteStateStore(db_file)
    store.put_state_cas("ns", "k1", b"clean", expected_version=0, updated_at_epoch_ms=10)
    with contextlib.closing(sqlite3.connect(db_file.resolved_path, timeout=5.0)) as conn, conn:
        conn.execute(
            "UPDATE operational_state SET payload_bytes = ? WHERE namespace = ? AND state_key = ?",
            (b"corrupt", "ns", "k1"),
        )
    with pytest.raises(ValueError, match="SHA-256"):
        store.get_state("ns", "k1")


def test_local_sqlite_cas_monotonicity_and_conflict(tmp_path: Path) -> None:
    """INV-006: LocalSqliteStateStore enforces optimistic CAS and the 256 KiB inline ceiling."""
    db_file = ContainedPath.from_parts(tmp_path, "state/bedrock.sqlite3")
    store = LocalSqliteStateStore(db_file, timeout_sec=10)
    assert isinstance(store, OperationalStatePort)

    assert store.get_state("connectors", "cursor-01") is None
    with pytest.raises(CasConflictError, match="expected_version"):
        store.put_state_cas(
            "connectors",
            "cursor-01",
            b"premature-v1",
            expected_version=1,
            updated_at_epoch_ms=100,
        )

    v1 = store.put_state_cas(
        "connectors",
        "cursor-01",
        b"offset:100",
        expected_version=0,
        updated_at_epoch_ms=1_000,
    )
    assert v1.version == 1
    assert v1.payload_bytes == b"offset:100"
    assert v1.payload_sha256 == compute_sha256_hex(b"offset:100")

    with pytest.raises(CasConflictError, match="expected_version"):
        store.put_state_cas(
            "connectors",
            "cursor-01",
            b"stale-create",
            expected_version=0,
            updated_at_epoch_ms=1_500,
        )

    v2 = store.put_state_cas(
        "connectors",
        "cursor-01",
        b"offset:250",
        expected_version=1,
        updated_at_epoch_ms=2_000,
        spill_artifact_uri=f"cas://sha256/{v1.payload_sha256}",
    )
    assert v2.version == 2
    assert v2.spill_artifact_uri == f"cas://sha256/{v1.payload_sha256}"

    fetched = store.get_state("connectors", "cursor-01")
    assert fetched == v2

    store.put_state_cas(
        "connectors",
        "cursor-00",
        b"offset:0",
        expected_version=0,
        updated_at_epoch_ms=2_100,
    )
    store.put_state_cas(
        "other_ns",
        "cursor-99",
        b"isolated",
        expected_version=0,
        updated_at_epoch_ms=2_200,
    )
    assert store.list_namespace_keys("connectors") == ("cursor-00", "cursor-01")
    assert store.list_namespace_keys("connectors", limit=1) == ("cursor-00",)

    oversized = b"x" * (MAX_INLINE_STATE_BYTES + 1)
    with pytest.raises(ValueError):
        store.put_state_cas(
            "connectors",
            "oversized",
            oversized,
            expected_version=0,
            updated_at_epoch_ms=3_000,
        )


@settings(max_examples=25, deadline=None)
@given(
    blobs=st.lists(st.binary(min_size=0, max_size=2048), min_size=1, max_size=8),
    updates=st.lists(st.binary(min_size=1, max_size=512), min_size=1, max_size=6),
)
def test_local_ports_hypothesis_conformance(blobs: list[bytes], updates: list[bytes]) -> None:
    """Property oracle: CAS deduplication and SQLite CAS version sequence match pure model."""
    with tempfile.TemporaryDirectory() as raw_dir:
        root = Path(raw_dir)
        lake = LocalCasArtifactLake(ContainedPath.from_parts(root, "cas"))
        store = LocalSqliteStateStore(ContainedPath.from_parts(root, "state.db"))

        seen_digests: set[str] = set()
        for blob in blobs:
            digest = compute_sha256_hex(blob)
            receipt = lake.put_blob(blob)
            assert receipt.deduplicated is (digest in seen_digests)
            seen_digests.add(digest)
            assert lake.get_blob(digest) == blob

        expected_ver = 0
        for idx, payload in enumerate(updates, start=1):
            rec = store.put_state_cas(
                "prop_ns",
                "prop_key",
                payload,
                expected_version=expected_ver,
                updated_at_epoch_ms=idx * 100,
            )
            assert rec.version == idx
            expected_ver = rec.version
        active = store.get_state("prop_ns", "prop_key")
        assert active is not None and active.version == len(updates)
