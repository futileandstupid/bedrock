"""Stream-injected CLI tests for ``bedrock.gateway.cli`` (INV-009, INV-010, INV-015)."""

import argparse
import io
import os
import sys
import textwrap
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from jezz.codes.discovery import discover_workspace_units
from jezz.guards import ContainedPath, read_bounded_text
from jezz.methodology.dossier import EngineeringDossier, audit_pce_dossier

from bedrock.aws import (
    AwsReconciliationReport,
    DynamoDescribeTableEnvelope,
    S3PublicAccessBlockEnvelope,
    S3SseConfigBody,
    S3SseDefaultRule,
    S3SseEnvelope,
    S3VersioningEnvelope,
)
from bedrock.gateway import BedrockSealReceipt, BedrockStatusReport, main, run_bedrock_cli


class _CliAwsError(Exception):
    """Structured AWS ClientError fake for CLI gateway dry-run/apply tests."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.response: dict[str, dict[str, str]] = {"Error": {"Code": code, "Message": code}}


@dataclass
class _CliCloudState:
    bucket_exists: bool = False
    pab: dict[str, bool] = field(default_factory=dict)
    sse: str = ""
    versioning: str = ""
    table_exists: bool = False
    del_prot: bool = False
    mutations: list[str] = field(default_factory=list)


class _CliFakeS3Read:
    """Read-only S3 observation methods for CLI gateway contract testing."""

    def __init__(self, state: _CliCloudState) -> None:
        self._st: _CliCloudState = state

    def head_bucket(self, *, Bucket: str) -> Mapping[str, str]:
        if not self._st.bucket_exists:
            raise _CliAwsError("404")
        return {"Bucket": Bucket}

    def get_public_access_block(self, *, Bucket: str) -> S3PublicAccessBlockEnvelope:
        _ = Bucket
        if not self._st.pab:
            raise _CliAwsError("NoSuchPublicAccessBlockConfiguration")
        return {"PublicAccessBlockConfiguration": dict(self._st.pab)}

    def get_bucket_encryption(self, *, Bucket: str) -> S3SseEnvelope:
        _ = Bucket
        if not self._st.sse:
            raise _CliAwsError("ServerSideEncryptionConfigurationNotFoundError")
        rule: S3SseDefaultRule = {
            "ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": self._st.sse}
        }
        return {"ServerSideEncryptionConfiguration": {"Rules": (rule,)}}

    def get_bucket_versioning(self, *, Bucket: str) -> S3VersioningEnvelope:
        _ = Bucket
        return {"Status": self._st.versioning} if self._st.versioning else {}


class _CliFakeS3(_CliFakeS3Read):
    """Mutating S3 convergence methods for CLI gateway contract testing."""

    def create_bucket(self, **kwargs: object) -> Mapping[str, str]:
        bucket = str(kwargs["Bucket"])
        self._st.bucket_exists = True
        self._st.mutations.append(f"create_bucket:{bucket}")
        return {"Location": f"/{bucket}"}

    def put_public_access_block(
        self,
        *,
        Bucket: str,
        PublicAccessBlockConfiguration: Mapping[str, bool],
    ) -> Mapping[str, str]:
        self._st.pab = dict(PublicAccessBlockConfiguration)
        self._st.mutations.append(f"put_pab:{Bucket}")
        return {"Bucket": Bucket}

    def put_bucket_encryption(
        self,
        *,
        Bucket: str,
        ServerSideEncryptionConfiguration: S3SseConfigBody,
    ) -> Mapping[str, str]:
        _ = ServerSideEncryptionConfiguration
        self._st.sse = "AES256"
        self._st.mutations.append(f"put_sse:{Bucket}")
        return {"Bucket": Bucket}

    def put_bucket_versioning(
        self,
        *,
        Bucket: str,
        VersioningConfiguration: Mapping[str, str],
    ) -> Mapping[str, str]:
        self._st.versioning = VersioningConfiguration["Status"]
        self._st.mutations.append(f"put_ver:{Bucket}")
        return {"Bucket": Bucket}


class _CliFakeDynamo:
    """DynamoDB control-plane contract fake for CLI gateway testing."""

    def __init__(self, state: _CliCloudState) -> None:
        self._st: _CliCloudState = state

    def describe_table(self, *, TableName: str) -> DynamoDescribeTableEnvelope:
        if not self._st.table_exists:
            raise _CliAwsError("ResourceNotFoundException")
        return {
            "Table": {
                "TableName": TableName,
                "BillingModeSummary": {"BillingMode": "PAY_PER_REQUEST"},
                "DeletionProtectionEnabled": self._st.del_prot,
            }
        }

    def create_table(self, **kwargs: object) -> Mapping[str, str]:
        t_name = str(kwargs["TableName"])
        self._st.table_exists = True
        self._st.del_prot = bool(kwargs.get("DeletionProtectionEnabled", False))
        self._st.mutations.append(f"create_table:{t_name}")
        return {"TableName": t_name}

    def update_table(
        self,
        *,
        TableName: str,
        DeletionProtectionEnabled: bool,
    ) -> Mapping[str, str]:
        self._st.del_prot = DeletionProtectionEnabled
        self._st.mutations.append(f"update_table:{TableName}")
        return {"TableName": TableName}


def _write_sample_manifest(root: Path) -> None:
    manifest_toml = textwrap.dedent(
        """\
        schema_version = "1.0"
        aws_region = "us-east-1"
        timeout_sec = 15

        [lake]
        bucket_name = "futile-bedrock-cli"
        key_prefix = "v1"

        [state]
        table_name = "futile_bedrock_cli_state"

        [index]
        storage_uri = "s3://futile-bedrock-cli/lancedb"
        table_name = "passages"
        """
    )
    cp = ContainedPath.from_parts(root, "bedrock.toml")
    cp.resolved_path.write_text(manifest_toml, encoding="utf-8")


def test_bedrock_cli_dry_run_and_apply_gate(tmp_path: Path) -> None:
    """INV-009: status and default reconcile never mutate cloud state; --apply converges."""
    _write_sample_manifest(tmp_path)
    cloud = _CliCloudState()
    s3 = _CliFakeS3(cloud)
    dyn = _CliFakeDynamo(cloud)

    status_out, status_err = io.StringIO(), io.StringIO()
    code_st = run_bedrock_cli(
        ("status", "--manifest", "bedrock.toml", "--format", "json"),
        workspace_root=tmp_path,
        stdout=status_out,
        stderr=status_err,
        s3_client=s3,
        dynamo_client=dyn,
    )
    assert code_st == 0 and status_err.getvalue() == ""
    parsed_status = BedrockStatusReport.model_validate_json(status_out.getvalue())
    assert parsed_status.compliant is False and cloud.mutations == []

    dry_out = io.StringIO()
    code_dry = run_bedrock_cli(
        ("reconcile", "--manifest", "bedrock.toml", "--format", "json"),
        workspace_root=tmp_path,
        stdout=dry_out,
        stderr=io.StringIO(),
        s3_client=s3,
        dynamo_client=dyn,
    )
    assert code_dry == 0
    dry_rep = AwsReconciliationReport.model_validate_json(dry_out.getvalue())
    assert dry_rep.dry_run is True and dry_rep.applied_actions == () and cloud.mutations == []

    apply_out = io.StringIO()
    code_apply = run_bedrock_cli(
        ("reconcile", "--manifest", "bedrock.toml", "--apply", "--format", "json"),
        workspace_root=tmp_path,
        stdout=apply_out,
        stderr=io.StringIO(),
        s3_client=s3,
        dynamo_client=dyn,
    )
    assert code_apply == 0
    apply_rep = AwsReconciliationReport.model_validate_json(apply_out.getvalue())
    assert apply_rep.dry_run is False and len(apply_rep.applied_actions) == 5
    assert len(cloud.mutations) == 5


def test_bedrock_cli_offline_markdown_seal_and_errors(tmp_path: Path) -> None:
    """Verify offline markdown status, error exit code 2, and workspace blueprint/dossier seal."""
    _write_sample_manifest(tmp_path)
    md_out = io.StringIO()
    assert (
        run_bedrock_cli(
            ("status", "--manifest", "bedrock.toml", "--offline"),
            workspace_root=tmp_path,
            stdout=md_out,
            stderr=io.StringIO(),
        )
        == 0
    )
    assert "futile-bedrock-cli" in md_out.getvalue()

    err_buf = io.StringIO()
    bad_code = run_bedrock_cli(
        ("status", "--manifest", "nonexistent.toml"),
        workspace_root=tmp_path,
        stdout=io.StringIO(),
        stderr=err_buf,
    )
    assert bad_code == 2 and "bedrock error:" in err_buf.getvalue()

    repo_root = Path(__file__).resolve().parents[1]
    bp_out = ContainedPath.from_parts(tmp_path, "sealed_blueprint.json")
    ds_out = ContainedPath.from_parts(tmp_path, "sealed_dossier.json")
    seal_stdout = io.StringIO()
    seal_code = run_bedrock_cli(
        (
            "seal",
            "--blueprint",
            str(bp_out.resolved_path),
            "--dossier",
            str(ds_out.resolved_path),
            "--format",
            "json",
        ),
        workspace_root=repo_root,
        stdout=seal_stdout,
        stderr=io.StringIO(),
    )
    assert seal_code == 0
    receipt = BedrockSealReceipt.model_validate_json(seal_stdout.getvalue())
    assert receipt.is_occupancy_sealed is True
    dossier = EngineeringDossier.model_validate_json(ds_out.resolved_path.read_text("utf-8"))
    audit = audit_pce_dossier(dossier, discover_workspace_units(repo_root))
    assert audit.is_occupancy_sealed is True


def test_bedrock_cli_atomic_seal_writes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """INV-010: bedrock seal stages blueprint/dossier writes atomically and preserves targets."""
    repo_root = Path(__file__).resolve().parents[1]
    bp_cp = ContainedPath.from_parts(tmp_path, "atomic_blueprint.json")
    ds_cp = ContainedPath.from_parts(tmp_path, "atomic_dossier.json")
    bp_cp.resolved_path.write_text("prior-blueprint", encoding="utf-8")
    ds_cp.resolved_path.write_text("prior-dossier", encoding="utf-8")

    def _fault_fsync(_fd: int) -> None:
        msg = "simulated seal fsync failure"
        raise OSError(msg)

    monkeypatch.setattr(os, "fsync", _fault_fsync)
    err_stream = io.StringIO()
    fail_code = run_bedrock_cli(
        (
            "seal",
            "--blueprint",
            str(bp_cp.resolved_path),
            "--dossier",
            str(ds_cp.resolved_path),
            "--format",
            "json",
        ),
        workspace_root=repo_root,
        stdout=io.StringIO(),
        stderr=err_stream,
    )
    assert fail_code == 2 and "bedrock error:" in err_stream.getvalue()
    assert bp_cp.resolved_path.read_text("utf-8") == "prior-blueprint"
    assert ds_cp.resolved_path.read_text("utf-8") == "prior-dossier"
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []


def test_bedrock_cli_main_entrypoint_and_system_exit_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-015: pyproject exposes bedrock=bedrock.gateway.cli:main@0.1.1 and guards SystemExit."""
    repo_root = Path(__file__).resolve().parents[1]
    pyproject_cp = ContainedPath.from_parts(repo_root, "pyproject.toml")
    pyproject_doc = tomllib.loads(read_bounded_text(pyproject_cp))
    project_tbl = pyproject_doc["project"]
    assert isinstance(project_tbl, Mapping)
    assert project_tbl["version"] == "0.1.1"
    scripts_tbl = project_tbl["scripts"]
    assert isinstance(scripts_tbl, Mapping)
    assert scripts_tbl["bedrock"] == "bedrock.gateway.cli:main"

    help_err = io.StringIO()
    assert run_bedrock_cli(("--help",), stdout=io.StringIO(), stderr=help_err) == 0
    assert help_err.getvalue() == ""
    assert run_bedrock_cli(("status", "--help"), stdout=io.StringIO(), stderr=io.StringIO()) == 0

    bad_top_err = io.StringIO()
    assert run_bedrock_cli(("--bogus-flag",), stdout=io.StringIO(), stderr=bad_top_err) == 2
    assert "bedrock error:" in bad_top_err.getvalue()

    bad_sub_err = io.StringIO()
    bad_sub_rc = run_bedrock_cli(
        ("status", "--bogus-flag"),
        stdout=io.StringIO(),
        stderr=bad_sub_err,
    )
    assert bad_sub_rc == 2
    assert "bedrock error:" in bad_sub_err.getvalue()

    monkeypatch.setattr(sys, "argv", ["bedrock", "--help"])
    with pytest.raises(SystemExit) as ok_exit:
        main()
    assert ok_exit.value.code == 0

    monkeypatch.setattr(sys, "argv", ["bedrock", "--bogus-flag"])
    with pytest.raises(SystemExit) as err_exit:
        main()
    assert err_exit.value.code == 2


def test_bedrock_cli_system_exit_code_normalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-015: run_bedrock_cli maps SystemExit(None|0) to 0, 1 to 1, and other codes to 2."""
    exit_codes: list[int | str | None] = [None, 1, 2, "custom parser abort"]

    def _raise_next_exit(
        _self: argparse.ArgumentParser,
        _args: Sequence[str] | None = None,
    ) -> argparse.Namespace:
        raise SystemExit(exit_codes.pop(0))

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", _raise_next_exit)

    none_err = io.StringIO()
    assert run_bedrock_cli(("status",), stdout=io.StringIO(), stderr=none_err) == 0
    assert none_err.getvalue() == ""

    one_err = io.StringIO()
    assert run_bedrock_cli(("status",), stdout=io.StringIO(), stderr=one_err) == 1
    assert "bedrock error:" in one_err.getvalue()

    two_err = io.StringIO()
    assert run_bedrock_cli(("status",), stdout=io.StringIO(), stderr=two_err) == 2
    assert "bedrock error:" in two_err.getvalue()

    msg_err = io.StringIO()
    assert run_bedrock_cli(("status",), stdout=io.StringIO(), stderr=msg_err) == 2
    assert "bedrock error: custom parser abort" in msg_err.getvalue()
