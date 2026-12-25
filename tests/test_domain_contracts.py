"""Contract, schema, URI, manifest reconciliation, and port tests for ``bedrock.domain``."""

import textwrap
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest
from jezz.guards import ContainedPath
from jezz.secrets import parse_keychain_uri, parse_op_uri, parse_pass_uri
from pydantic import ValidationError

from bedrock.domain import (
    ArtifactLakePort,
    ArtifactRef,
    ArtifactWriteReceipt,
    BedrockActionKind,
    CasConflictError,
    HybridIndexPort,
    HybridSearchHit,
    IndexedPassage,
    ObservedAwsFootprint,
    OperationalStatePort,
    ProvenanceSpan,
    ToolOutputSpillReceipt,
    VersionedStateRecord,
    compute_sha256_hex,
    load_bedrock_manifest,
    parse_bedrock_manifest_toml,
    parse_credential_vault_uri,
    plan_bedrock_reconciliation,
    verify_content_sha256,
)


@dataclass(frozen=True)
class _FakeLake:
    blobs: dict[str, bytes]
    sha256_hex: str

    def put_blob(
        self,
        payload: bytes,
        *,
        media_type: str = "application/octet-stream",
    ) -> ArtifactWriteReceipt:
        return ArtifactWriteReceipt(
            artifact_uri=f"cas://sha256/{self.sha256_hex}",
            sha256_hex=self.sha256_hex,
            size_bytes=len(self.blobs[self.sha256_hex]),
            media_type=media_type,
        )

    def get_blob(self, sha256_hex: str) -> bytes:
        return self.blobs[self.sha256_hex]

    def head_blob(self, sha256_hex: str) -> ArtifactRef | None:
        return ArtifactRef(
            scheme="cas",
            uri=f"cas://sha256/{self.sha256_hex}",
            sha256_hex=self.sha256_hex,
            size_bytes=len(self.blobs[self.sha256_hex]),
        )

    def spill_tool_output(
        self,
        raw_text: str,
        *,
        preview_bytes: int = 4096,
    ) -> ToolOutputSpillReceipt:
        raw = self.blobs[self.sha256_hex]
        return ToolOutputSpillReceipt(
            artifact_uri=f"cas://sha256/{self.sha256_hex}",
            sha256_hex=self.sha256_hex,
            total_bytes=len(raw),
            preview_text=raw.decode("utf-8")[:preview_bytes],
            truncated=False,
        )


@dataclass(frozen=True)
class _FakeState:
    record: VersionedStateRecord

    def get_state(self, namespace: str, state_key: str) -> VersionedStateRecord | None:
        return self.record

    def put_state_cas(
        self,
        namespace: str,
        state_key: str,
        payload_bytes: bytes,
        *,
        expected_version: int,
        updated_at_epoch_ms: int,
        spill_artifact_uri: str | None = None,
    ) -> VersionedStateRecord:
        return self.record

    def list_namespace_keys(self, namespace: str, *, limit: int = 100) -> tuple[str, ...]:
        return (self.record.state_key,)


@dataclass(frozen=True)
class _FakeIndex:
    hits: tuple[HybridSearchHit, ...] = ()

    def upsert_passages(self, passages: Sequence[IndexedPassage]) -> int:
        return len(passages) + (0 * len(self.hits))

    def search_hybrid(
        self,
        corpus_namespace: str,
        query_text: str,
        *,
        query_embedding: tuple[float, ...] = (),
        top_k: int = 10,
        lexical_weight: float = 0.5,
    ) -> tuple[HybridSearchHit, ...]:
        return self.hits


def test_sha256_content_addressing_and_provenance_spans() -> None:
    """INV-001 & INV-003: Content-addressed SHA-256 verification and monotonic ProvenanceSpan."""
    payload = b"canonical-core-event-frame"
    digest = compute_sha256_hex(payload)
    assert len(digest) == 64
    assert verify_content_sha256(payload, digest) is True
    assert verify_content_sha256(payload, digest.upper()) is True
    assert verify_content_sha256(b"tampered", digest) is False
    assert verify_content_sha256(payload, "not-a-sha256") is False

    span = ProvenanceSpan(
        artifact_uri=f"cas://sha256/{digest}",
        artifact_sha256=digest,
        start_byte=0,
        end_byte=len(payload),
    )
    passage = IndexedPassage(
        passage_id="psg-001",
        corpus_namespace="research",
        text="canonical-core-event-frame",
        provenance=span,
        embedding=(0.25, -0.5, 0.75),
    )
    hit = HybridSearchHit(
        passage=passage,
        lexical_score=0.8,
        vector_score=0.9,
        fused_score=0.85,
    )
    assert hit.passage.provenance.end_byte == len(payload)

    with pytest.raises(ValidationError, match="exceeds end_byte"):
        ProvenanceSpan(
            artifact_uri=f"cas://sha256/{digest}",
            artifact_sha256=digest,
            start_byte=10,
            end_byte=4,
        )


def test_vault_uri_and_manifest_reconciliation_plan(tmp_path: Path) -> None:
    """INV-004: Closed vault URI schemes and non-destructive AWS S3/DynamoDB drift planning."""
    pass_ref = parse_credential_vault_uri("pass://AI-Keys/aws-bedrock/access_key")
    assert pass_ref.scheme == "pass"
    assert pass_ref.segments == ("AI-Keys", "aws-bedrock", "access_key")
    assert parse_credential_vault_uri("keychain://bedrock-aws/default").scheme == "keychain"
    assert parse_credential_vault_uri("op://Infra/aws/secret").scheme == "op"
    assert parse_credential_vault_uri("env://AWS_PROFILE_NAME").scheme == "env"

    for invalid_uri in (
        "http://example.com/secret",
        "env://lowercase_bad",
        "keychain://only-one-segment",
        "pass://single",
        "pass://vault/../escape",
        "pass://vault/-flag/key",
        "missing-scheme",
    ):
        with pytest.raises(ValueError):
            parse_credential_vault_uri(invalid_uri)

    toml_doc = textwrap.dedent(
        """\
        schema_version = "1.0"
        aws_region = "us-east-1"
        timeout_sec = 20
        credentials_uri = "pass://AI-Keys/aws-bedrock/profile"

        [lake]
        bucket_name = "futile-bedrock-lake"
        key_prefix = "v1"
        enforce_versioning = true
        sse_algorithm = "AES256"

        [state]
        table_name = "futile_bedrock_state"

        [index]
        storage_uri = "s3://futile-bedrock-lake/lancedb"
        table_name = "passages"
        """
    )
    manifest_file = ContainedPath.from_parts(tmp_path, "bedrock.toml")
    manifest_file.resolved_path.write_text(toml_doc, encoding="utf-8")
    manifest = load_bedrock_manifest(manifest_file)
    assert manifest.aws_region == "us-east-1"

    plan_missing = plan_bedrock_reconciliation(manifest, ObservedAwsFootprint())
    assert plan_missing.compliant is False
    assert tuple(a.action for a in plan_missing.actions) == (
        BedrockActionKind.CREATE_S3_BUCKET,
        BedrockActionKind.ENFORCE_S3_PUBLIC_ACCESS_BLOCK,
        BedrockActionKind.ENABLE_S3_ENCRYPTION,
        BedrockActionKind.ENABLE_S3_VERSIONING,
        BedrockActionKind.CREATE_DYNAMO_TABLE,
    )

    unprotected_table_obs = ObservedAwsFootprint(
        bucket_exists=True,
        public_access_blocked=True,
        encryption_enabled=True,
        versioning_enabled=True,
        table_exists=True,
        pay_per_request_active=True,
        deletion_protection_enabled=False,
    )
    plan_table_fix = plan_bedrock_reconciliation(manifest, unprotected_table_obs)
    assert tuple(a.action for a in plan_table_fix.actions) == (
        BedrockActionKind.ENABLE_DYNAMO_DELETION_PROTECTION,
    )

    aligned_obs = ObservedAwsFootprint(
        bucket_exists=True,
        public_access_blocked=True,
        encryption_enabled=True,
        versioning_enabled=True,
        table_exists=True,
        pay_per_request_active=True,
        deletion_protection_enabled=True,
    )
    assert plan_bedrock_reconciliation(manifest, aligned_obs).compliant is True

    with pytest.raises(ValueError, match="IPv4"):
        parse_bedrock_manifest_toml(toml_doc.replace("futile-bedrock-lake", "192.168.1.10", 1))


def test_vault_uri_interior_spaces_and_fail_closed_guards() -> None:
    """INV-013: Vault URIs admit interior ASCII spaces (1..128) matching jezz.secrets."""
    gemini_uri = "pass://AI-Keys/Gemini Developer API/API Key"
    gemini_ref = parse_credential_vault_uri(gemini_uri)
    jezz_gemini = parse_pass_uri(gemini_uri)
    assert gemini_ref.scheme == "pass" and gemini_ref.uri == jezz_gemini.uri
    assert gemini_ref.segments == ("AI-Keys", "Gemini Developer API", "API Key")

    cap_uri = "pass://AI-Keys/Capacities/API Key"
    assert parse_credential_vault_uri(cap_uri).uri == parse_pass_uri(cap_uri).uri

    op_uri = "op://Shared Infra/AWS Prod/API Credentials/Secret Access Key"
    op_ref = parse_credential_vault_uri(op_uri)
    assert op_ref.scheme == "op" and op_ref.uri == parse_op_uri(op_uri).uri

    kc_uri = "keychain://Gemini Developer API/Default Account"
    kc_ref = parse_credential_vault_uri(kc_uri)
    assert kc_ref.scheme == "keychain" and kc_ref.uri == parse_keychain_uri(kc_uri).uri

    max_seg = "A" + (" " * 126) + "Z"
    assert parse_credential_vault_uri("pass://a/b/c").segments == ("a", "b", "c")
    assert parse_credential_vault_uri(f"pass://AI-Keys/{max_seg}/Key").segments[1] == max_seg

    rejected_uris = (
        " pass://AI-Keys/Capacities/API Key",
        "pass://AI-Keys/Capacities/API Key ",
        "pass:// AI-Keys/Capacities/API Key",
        "pass://AI-Keys/ Capacities/API Key",
        "pass://AI-Keys/Capacities /API Key",
        "op://Infra/ Item/Key",
        "keychain://Service /Account",
        "pass://AI-Keys/Gemini\tAPI/API Key",
        "pass://AI-Keys/Gemini\nAPI/API Key",
        "pass://AI-Keys/Gemini\rAPI/API Key",
        "pass://AI-Keys/Capacities/API Key\n",
        "pass://AI-Keys/Gemini\x7fAPI/API Key",
        "pass://AI-Keys/Gemini\x1fAPI/API Key",
        "pass://AI-Keys/-option flag/API Key",
        "pass://AI-Keys/./API Key",
        "pass://AI-Keys/../API Key",
        "pass://AI-Keys//API Key",
        "pass://AI-Keys/Capacities/",
        f"pass://AI-Keys/{'A' * 129}/Key",
        "env://GEMINI API KEY",
        "env:// GEMINI_API_KEY",
        "env://GEMINI_API_KEY ",
    )
    for bad_uri in rejected_uris:
        with pytest.raises(ValueError):
            parse_credential_vault_uri(bad_uri)


def test_runtime_checkable_ports_and_domain_receipts() -> None:
    """Verify runtime_checkable hexagonal protocols and receipt/state schemas."""
    raw = b"monty-cbor-snapshot"
    digest = compute_sha256_hex(raw)
    rec = VersionedStateRecord(
        namespace="monty_sessions",
        state_key="sess-01",
        version=1,
        payload_bytes=raw,
        payload_sha256=digest,
        updated_at_epoch_ms=1_700_000_000_000,
    )
    spill = ToolOutputSpillReceipt(
        artifact_uri=f"cas://sha256/{digest}",
        sha256_hex=digest,
        total_bytes=len(raw),
        preview_text="monty-cbor-snapshot",
        truncated=False,
    )
    write_rcpt = ArtifactWriteReceipt(
        artifact_uri=f"cas://sha256/{digest}",
        sha256_hex=digest,
        size_bytes=len(raw),
    )
    ref = ArtifactRef(
        scheme="cas",
        uri=f"cas://sha256/{digest}",
        sha256_hex=digest,
        size_bytes=len(raw),
    )
    assert "version 1" in str(CasConflictError("expected version 1, found 2"))
    assert write_rcpt.size_bytes == len(raw) and ref.size_bytes == len(raw) and not spill.truncated
    assert isinstance(_FakeLake({digest: raw}, digest), ArtifactLakePort)
    assert isinstance(_FakeState(rec), OperationalStatePort)
    assert isinstance(_FakeIndex(), HybridIndexPort)
