"""WAL-mode SQLite ``OperationalStatePort`` enforcing optimistic CAS transitions (INV-006)."""

import contextlib
import sqlite3
from typing import Final

from jezz.guards import ContainedPath, IdentifierStr, NonNegativeInt, ShortText, jezz_callable

from bedrock.domain import (
    BoundedCasVersion,
    BoundedInlineStateBytes,
    BoundedKeyPageLimit,
    BoundedSdkTimeoutSec,
    CasConflictError,
    VersionedStateRecord,
    admits_cas_transition,
    clamp_timeout_sec,
    compute_sha256_hex,
    fits_inline_state_budget,
    next_cas_version,
    verify_content_sha256,
)

_INIT_SCHEMA_SQL: Final[str] = """
CREATE TABLE IF NOT EXISTS operational_state (
    namespace TEXT NOT NULL,
    state_key TEXT NOT NULL,
    version INTEGER NOT NULL,
    payload_bytes BLOB NOT NULL,
    payload_sha256 TEXT NOT NULL,
    updated_at_epoch_ms INTEGER NOT NULL,
    spill_artifact_uri TEXT,
    PRIMARY KEY (namespace, state_key)
) STRICT
"""
_SELECT_RECORD_SQL: Final[str] = """
SELECT version, payload_bytes, payload_sha256, updated_at_epoch_ms, spill_artifact_uri
FROM operational_state
WHERE namespace = ? AND state_key = ?
"""
_SELECT_VERSION_SQL: Final[str] = """
SELECT version FROM operational_state WHERE namespace = ? AND state_key = ?
"""
_INSERT_STATE_SQL: Final[str] = """
INSERT INTO operational_state (
    namespace,
    state_key,
    version,
    payload_bytes,
    payload_sha256,
    updated_at_epoch_ms,
    spill_artifact_uri
) VALUES (?, ?, ?, ?, ?, ?, ?)
"""
_UPDATE_STATE_CAS_SQL: Final[str] = """
UPDATE operational_state
SET version = ?,
    payload_bytes = ?,
    payload_sha256 = ?,
    updated_at_epoch_ms = ?,
    spill_artifact_uri = ?
WHERE namespace = ? AND state_key = ? AND version = ?
"""
_LIST_KEYS_SQL: Final[str] = """
SELECT state_key
FROM operational_state
WHERE namespace = ?
ORDER BY state_key ASC
LIMIT ?
"""


def _apply_sqlite_cas_write(
    conn: sqlite3.Connection,
    record: VersionedStateRecord,
    expected_version: int,
) -> None:
    if expected_version == 0:
        try:
            conn.execute(
                _INSERT_STATE_SQL,
                (
                    record.namespace,
                    record.state_key,
                    record.version,
                    record.payload_bytes,
                    record.payload_sha256,
                    record.updated_at_epoch_ms,
                    record.spill_artifact_uri,
                ),
            )
        except sqlite3.IntegrityError as exc:
            msg = (
                f"CAS create conflict on '{record.namespace}/{record.state_key}': "
                "expected_version=0 but record already exists."
            )
            raise CasConflictError(msg) from exc
        return
    cursor = conn.execute(
        _UPDATE_STATE_CAS_SQL,
        (
            record.version,
            record.payload_bytes,
            record.payload_sha256,
            record.updated_at_epoch_ms,
            record.spill_artifact_uri,
            record.namespace,
            record.state_key,
            expected_version,
        ),
    )
    if cursor.rowcount != 1:
        msg = (
            f"CAS update conflict on '{record.namespace}/{record.state_key}': "
            f"expected_version={expected_version} did not match active row."
        )
        raise CasConflictError(msg)


class LocalSqliteStateStore:
    """Confined WAL-mode SQLite ``OperationalStatePort`` enforcing optimistic CAS (INV-006)."""

    @jezz_callable
    def __init__(
        self,
        db_path: ContainedPath,
        *,
        timeout_sec: BoundedSdkTimeoutSec = 15,
    ) -> None:
        """Initialize WAL-mode SQLite state store confined to ``db_path``."""
        self._db_path: ContainedPath = db_path
        self._timeout_sec: int = clamp_timeout_sec(timeout_sec)
        self._db_path.resolved_path.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.closing(self._connect()) as conn, conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(_INIT_SCHEMA_SQL)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(
            self._db_path.resolved_path,
            timeout=float(self._timeout_sec),
        )

    @jezz_callable
    def get_state(
        self,
        namespace: IdentifierStr,
        state_key: IdentifierStr,
    ) -> VersionedStateRecord | None:
        """Fetch and verify active ``VersionedStateRecord`` for ``(namespace, state_key)``."""
        with contextlib.closing(self._connect()) as conn:
            row = conn.execute(_SELECT_RECORD_SQL, (namespace, state_key)).fetchone()
        if row is None:
            return None
        ver, raw_bytes, sha_hex, updated_ms, spill_uri = row
        payload = bytes(raw_bytes)
        if not verify_content_sha256(payload, str(sha_hex)):
            msg = f"SHA-256 payload corruption detected in SQLite state '{namespace}/{state_key}'."
            raise ValueError(msg)
        return VersionedStateRecord(
            namespace=namespace,
            state_key=state_key,
            version=int(ver),
            payload_bytes=payload,
            payload_sha256=str(sha_hex),
            updated_at_epoch_ms=int(updated_ms),
            spill_artifact_uri=str(spill_uri) if spill_uri is not None else None,
        )

    @jezz_callable
    def put_state_cas(
        self,
        namespace: IdentifierStr,
        state_key: IdentifierStr,
        payload_bytes: BoundedInlineStateBytes,
        *,
        expected_version: BoundedCasVersion,
        updated_at_epoch_ms: NonNegativeInt,
        spill_artifact_uri: ShortText | None = None,
    ) -> VersionedStateRecord:
        """Conditionally advance state from ``expected_version`` to ``expected_version + 1``."""
        if not fits_inline_state_budget(len(payload_bytes)):
            msg = f"State payload ({len(payload_bytes)} bytes) exceeds 256 KiB inline ceiling."
            raise ValueError(msg)
        with contextlib.closing(self._connect()) as conn, conn:
            row = conn.execute(_SELECT_VERSION_SQL, (namespace, state_key)).fetchone()
            current_ver = int(row[0]) if row is not None else 0
            if not admits_cas_transition(current_ver, expected_version):
                msg = (
                    f"CAS conflict on '{namespace}/{state_key}': "
                    f"expected_version={expected_version}, active_version={current_ver}."
                )
                raise CasConflictError(msg)
            record = VersionedStateRecord(
                namespace=namespace,
                state_key=state_key,
                version=next_cas_version(current_ver),
                payload_bytes=payload_bytes,
                payload_sha256=compute_sha256_hex(payload_bytes),
                updated_at_epoch_ms=updated_at_epoch_ms,
                spill_artifact_uri=spill_artifact_uri,
            )
            _apply_sqlite_cas_write(conn, record, expected_version)
        return record

    @jezz_callable
    def list_namespace_keys(
        self,
        namespace: IdentifierStr,
        *,
        limit: BoundedKeyPageLimit = 100,
    ) -> tuple[IdentifierStr, ...]:
        """Return lexicographically ordered ``state_key`` identifiers in ``namespace``."""
        with contextlib.closing(self._connect()) as conn:
            rows = conn.execute(_LIST_KEYS_SQL, (namespace, limit)).fetchmany(limit)
        return tuple(str(item[0]) for item in rows)
