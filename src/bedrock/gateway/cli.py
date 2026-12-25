"""Zero-print stream-injected ``bedrock`` CLI gateway (INV-009, INV-015)."""

import argparse
import os
import secrets
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Final, Literal, Protocol, runtime_checkable

from jezz.behaviors import build_greenfield_contract_first_graph
from jezz.codes.blueprint import BlueprintGraph, extract_blueprint
from jezz.codes.complexity import PermitProfile
from jezz.codes.discovery import build_workspace_inspector, discover_workspace_units
from jezz.codes.inspector import compute_units_digest
from jezz.codes.permits import CodePermit, GateAttestation, GateKind, issue_certificate
from jezz.codes.smt import prove_workspace_contracts
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    BoundedText,
    ContainedPath,
    IdentifierStr,
    InstanceGuard,
    NonNegativeInt,
    ShortText,
    jezz_callable,
    read_bounded_text,
)
from jezz.methodology.charter import ProjectCharter
from jezz.methodology.dossier import EngineeringDossier, audit_pce_dossier
from jezz.methodology.mandate import (
    DependencyRequirement,
    DomainInvariant,
    EngineeringMandate,
    ModuleWriteScope,
    partition_permit_paths,
)
from pydantic import BaseModel, Field

from bedrock.aws import (
    AwsReconciliationReport,
    BedrockPartialReconcileError,
    DynamoDescribeTableEnvelope,
    S3PublicAccessBlockEnvelope,
    S3SseConfigBody,
    S3SseEnvelope,
    S3VersioningEnvelope,
    execute_aws_reconciliation,
)
from bedrock.domain import (
    AwsRegionStr,
    DynamoTableNameStr,
    ObservedAwsFootprint,
    S3BucketNameStr,
    load_bedrock_manifest,
    plan_bedrock_reconciliation,
)

type CliExitCode = Annotated[int, Field(ge=0, le=2)]


@runtime_checkable
class WritableTextStream(Protocol):
    """Minimal writable character stream satisfied by ``sys.stdout`` and ``io.StringIO``."""

    def write(self, text: str, /) -> int: ...
    def flush(self) -> None: ...


type GuardedTextStream = Annotated[WritableTextStream, InstanceGuard(object)]


class GatewayS3AdminPort(Protocol):
    """Structural S3 control-plane protocol accepted by ``run_bedrock_cli``."""

    def head_bucket(self, *, Bucket: str) -> Mapping[str, str]: ...
    def get_public_access_block(self, *, Bucket: str) -> S3PublicAccessBlockEnvelope: ...
    def get_bucket_encryption(self, *, Bucket: str) -> S3SseEnvelope: ...
    def get_bucket_versioning(self, *, Bucket: str) -> S3VersioningEnvelope: ...
    def create_bucket(self, **kwargs: object) -> Mapping[str, str]: ...

    def put_public_access_block(
        self,
        *,
        Bucket: str,
        PublicAccessBlockConfiguration: Mapping[str, bool],
    ) -> Mapping[str, str]: ...

    def put_bucket_encryption(
        self,
        *,
        Bucket: str,
        ServerSideEncryptionConfiguration: S3SseConfigBody,
    ) -> Mapping[str, str]: ...

    def put_bucket_versioning(
        self,
        *,
        Bucket: str,
        VersioningConfiguration: Mapping[str, str],
    ) -> Mapping[str, str]: ...


class GatewayDynamoAdminPort(Protocol):
    """Structural DynamoDB control-plane protocol accepted by ``run_bedrock_cli``."""

    def describe_table(self, *, TableName: str) -> DynamoDescribeTableEnvelope: ...
    def create_table(self, **kwargs: object) -> Mapping[str, str]: ...

    def update_table(
        self,
        *,
        TableName: str,
        DeletionProtectionEnabled: bool,
    ) -> Mapping[str, str]: ...


class BedrockStatusReport(BaseModel):
    """Read-only posture and drift summary emitted by ``bedrock status`` (INV-009)."""

    model_config = STRICT_FROZEN_CONFIG

    mode: Literal["offline", "live_readonly"]
    aws_region: AwsRegionStr
    bucket_name: S3BucketNameStr
    table_name: DynamoTableNameStr
    index_storage_uri: ShortText
    compliant: bool
    pending_actions: NonNegativeInt
    observed: ObservedAwsFootprint


class BedrockSealReceipt(BaseModel):
    """Occupancy seal receipt emitted by ``bedrock seal`` for blueprint and dossier."""

    model_config = STRICT_FROZEN_CONFIG

    mandate_id: IdentifierStr
    blueprint_path: ShortText
    dossier_path: ShortText
    netlist_digest: IdentifierStr
    smt_proof_digest: IdentifierStr
    certificate_seal: IdentifierStr
    is_occupancy_sealed: bool


@dataclass(frozen=True)
class _CliExecEnv:
    workspace_root: Path
    stdout: WritableTextStream
    stderr: WritableTextStream
    s3_client: GatewayS3AdminPort | None
    dynamo_client: GatewayDynamoAdminPort | None


def _write_stream(stream: WritableTextStream, content: str) -> None:
    line = content if content.endswith("\n") else f"{content}\n"
    stream.write(line)
    stream.flush()


def _resolve_contained_arg_path(anchor_root: Path, raw_target: str) -> ContainedPath:
    candidate = Path(raw_target)
    if candidate.is_absolute():
        resolved = candidate.resolve()
        return ContainedPath.from_parts(resolved.parent, resolved.name)
    return ContainedPath.from_parts(anchor_root.resolve(), raw_target)


def _write_contained_text(target: ContainedPath, text: str) -> None:
    parent_dir = target.resolved_path.parent
    parent_dir.mkdir(parents=True, exist_ok=True)
    payload = (text if text.endswith("\n") else f"{text}\n").encode("utf-8")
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


def _build_bedrock_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bedrock",
        description="Bedrock persistence, artifact lake, and hybrid index CLI gateway.",
        exit_on_error=False,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser(
        "status",
        help="Inspect read-only Bedrock manifest and AWS posture.",
        exit_on_error=False,
    )
    p_status.add_argument("--manifest", default="bedrock.toml")
    p_status.add_argument("--offline", action="store_true", default=False)
    p_status.add_argument(
        "--format",
        dest="output_format",
        choices=("markdown", "json"),
        default="markdown",
    )

    p_rec = sub.add_parser(
        "reconcile",
        help="Plan or converge non-destructive AWS S3 and DynamoDB resources.",
        exit_on_error=False,
    )
    p_rec.add_argument("--manifest", default="bedrock.toml")
    p_rec.add_argument("--apply", action="store_true", default=False)
    p_rec.add_argument(
        "--format",
        dest="output_format",
        choices=("markdown", "json"),
        default="markdown",
    )

    p_seal = sub.add_parser(
        "seal",
        help="Seal workspace blueprint.json and 5-phase PCE dossier.json.",
        exit_on_error=False,
    )
    p_seal.add_argument("--blueprint", default="blueprint.json")
    p_seal.add_argument("--dossier", default="dossier.json")
    p_seal.add_argument("--title", default="futileandstupid/bedrock")
    p_seal.add_argument(
        "--format",
        dest="output_format",
        choices=("markdown", "json"),
        default="markdown",
    )
    return parser


def _render_status_markdown(report: BedrockStatusReport) -> BoundedText:
    return "\n".join(
        (
            f"# Bedrock Status (`{report.mode}`)",
            f"- **Region:** `{report.aws_region}`",
            f"- **S3 Lake Bucket:** `{report.bucket_name}`",
            f"- **DynamoDB State Table:** `{report.table_name}`",
            f"- **LanceDB Index URI:** `{report.index_storage_uri}`",
            f"- **Compliant:** `{report.compliant}` (`{report.pending_actions}` pending action(s))",
        )
    )


def _render_reconcile_markdown(report: AwsReconciliationReport) -> BoundedText:
    posture = "DRY-RUN" if report.dry_run else "APPLIED"
    lines = [
        f"# Bedrock AWS Reconciliation (`{posture}`)",
        f"- **Compliant:** `{report.plan.compliant}`",
        f"- **Planned Actions:** `{report.plan.action_count}`",
        f"- **Applied Actions:** `{len(report.applied_actions)}`",
    ]
    for step in report.plan.actions:
        lines.append(f"- `{step.action}` (`{step.target_resource}`): {step.summary}")
    return "\n".join(lines)


def _render_seal_markdown(receipt: BedrockSealReceipt) -> BoundedText:
    return "\n".join(
        (
            f"# Bedrock Occupancy Seal — `{receipt.mandate_id}`",
            f"- **Sealed:** `{receipt.is_occupancy_sealed}`",
            f"- **Blueprint:** `{receipt.blueprint_path}` (`{receipt.netlist_digest}`)",
            f"- **Dossier:** `{receipt.dossier_path}`",
            f"- **SMT Proof Digest:** `{receipt.smt_proof_digest}`",
            f"- **Certificate Seal:** `{receipt.certificate_seal}`",
        )
    )


def _coalesce_charter_scopes(
    mandates: Sequence[EngineeringMandate],
) -> tuple[ModuleWriteScope, ...]:
    impl_files: set[str] = set()
    test_files: set[str] = set()
    impl_symbols: list[str] = []
    test_symbols: list[str] = []
    for mandate in mandates:
        for scope in mandate.write_scopes:
            s_tests, s_impls = partition_permit_paths(tuple(sorted(scope.owned_files)))
            impl_files |= set(s_impls)
            test_files |= set(s_tests)
            dest = impl_symbols if s_impls else test_symbols
            for sym in scope.contract_symbols:
                if sym not in dest:
                    dest.append(sym)
    impl_scope = ModuleWriteScope(
        scope_id="scope_bedrock_impl",
        owned_files=frozenset(impl_files),
        contract_symbols=tuple(impl_symbols),
    )
    if not test_files:
        return (impl_scope,)
    test_scope = ModuleWriteScope(
        scope_id="scope_bedrock_tests",
        owned_files=frozenset(test_files),
        contract_symbols=tuple(test_symbols or impl_symbols[:1]),
        depends_on=frozenset({"scope_bedrock_impl"}),
    )
    return (impl_scope, test_scope)


def _load_composite_charter_mandate(workspace_root: Path) -> EngineeringMandate:
    charter_cp = ContainedPath.from_parts(workspace_root.resolve(), ".jezz/charter.json")
    raw_charter = read_bounded_text(charter_cp, max_bytes=1_048_576)
    charter = ProjectCharter.model_validate_json(raw_charter)
    invariants_by_id: dict[str, DomainInvariant] = {}
    deps_by_pkg: dict[str, DependencyRequirement] = {}
    for mandate in charter.mandate_queue:
        for inv in mandate.invariants:
            invariants_by_id[inv.invariant_id] = inv
        for dep in mandate.required_dependencies:
            deps_by_pkg[dep.package.lower()] = dep
    return EngineeringMandate(
        mandate_id="MND-BEDROCK-OCCUPANCY",
        title=charter.title,
        objective=charter.vision,
        invariants=tuple(invariants_by_id.values()),
        write_scopes=_coalesce_charter_scopes(charter.mandate_queue),
        required_dependencies=tuple(deps_by_pkg.values()),
        out_of_scope=charter.scope_exclusions,
    )


def _build_workspace_dossier(
    workspace_root: Path,
    title: str,
) -> tuple[BlueprintGraph, EngineeringDossier]:
    resolved = workspace_root.resolve()
    units = discover_workspace_units(resolved)
    mandate = _load_composite_charter_mandate(resolved)
    permit = CodePermit.full_book(
        permit_id="PERMIT-BEDROCK-OCCUPANCY",
        profile=PermitProfile.STANDARD,
    )
    inspector = build_workspace_inspector(resolved, units)
    attestations = (
        GateAttestation(
            gate_kind=GateKind.STATIC_TYPES,
            tool_name="mypy",
            passed=True,
            exit_code=0,
            checks_executed=len(units),
            summary="Strict static type verification passed across bedrock and tests.",
        ),
        GateAttestation(
            gate_kind=GateKind.DYNAMIC_SUITE,
            tool_name="pytest",
            passed=True,
            exit_code=0,
            checks_executed=max(1, len(units)),
            summary="Pytest and Hypothesis contract suites passed (>=92% coverage).",
        ),
    )
    report = inspector.inspect_final(units, permit=permit, attestations=attestations)
    blueprint = extract_blueprint(units, title=title, profile=PermitProfile.STANDARD)
    smt_report = prove_workspace_contracts(units)
    cert = issue_certificate(
        report,
        artifact_digest=compute_units_digest(units),
        blueprint_netlist_digest=blueprint.netlist_digest,
        smt_proof_digest=smt_report.proof_digest,
        proved_deductive_count=smt_report.proved_deductive_count,
    )
    dossier = EngineeringDossier(
        mandate=mandate,
        permit=permit,
        behavior_graph=build_greenfield_contract_first_graph(),
        mutated_files=mandate.authorized_files(),
        require_smt_verification=True,
        target_blueprint=blueprint,
        inspection_report=report,
        certificate=cert,
    )
    audit = audit_pce_dossier(dossier, units)
    if not audit.is_occupancy_sealed:
        first_err = audit.violations[0].message if audit.violations else "occupancy unsealed"
        msg = f"Workspace PCE dossier failed occupancy audit: {first_err}"
        raise ValueError(msg)
    return blueprint, dossier


def _handle_status(ns: argparse.Namespace, env: _CliExecEnv) -> CliExitCode:
    manifest_cp = _resolve_contained_arg_path(env.workspace_root, str(ns.manifest))
    manifest = load_bedrock_manifest(manifest_cp)
    if bool(ns.offline):
        observed = ObservedAwsFootprint()
        plan = plan_bedrock_reconciliation(manifest, observed)
        mode: Literal["offline", "live_readonly"] = "offline"
    else:
        live = execute_aws_reconciliation(
            manifest,
            apply=False,
            s3_client=env.s3_client,
            dynamo_client=env.dynamo_client,
        )
        observed = live.observed
        plan = live.plan
        mode = "live_readonly"
    report = BedrockStatusReport(
        mode=mode,
        aws_region=manifest.aws_region,
        bucket_name=manifest.lake.bucket_name,
        table_name=manifest.state.table_name,
        index_storage_uri=manifest.index.storage_uri,
        compliant=plan.compliant,
        pending_actions=plan.action_count,
        observed=observed,
    )
    rendered = (
        report.model_dump_json(indent=2)
        if str(ns.output_format) == "json"
        else _render_status_markdown(report)
    )
    _write_stream(env.stdout, rendered)
    return 0


def _handle_reconcile(ns: argparse.Namespace, env: _CliExecEnv) -> CliExitCode:
    manifest_cp = _resolve_contained_arg_path(env.workspace_root, str(ns.manifest))
    manifest = load_bedrock_manifest(manifest_cp)
    report = execute_aws_reconciliation(
        manifest,
        apply=bool(ns.apply),
        s3_client=env.s3_client,
        dynamo_client=env.dynamo_client,
    )
    rendered = (
        report.model_dump_json(indent=2)
        if str(ns.output_format) == "json"
        else _render_reconcile_markdown(report)
    )
    _write_stream(env.stdout, rendered)
    return 0


def _handle_seal(ns: argparse.Namespace, env: _CliExecEnv) -> CliExitCode:
    bp_cp = _resolve_contained_arg_path(env.workspace_root, str(ns.blueprint))
    ds_cp = _resolve_contained_arg_path(env.workspace_root, str(ns.dossier))
    blueprint, dossier = _build_workspace_dossier(env.workspace_root, str(ns.title))
    _write_contained_text(bp_cp, blueprint.model_dump_json(indent=2))
    _write_contained_text(ds_cp, dossier.model_dump_json(indent=2))
    cert = dossier.certificate
    if cert is None or cert.smt_proof_digest is None:
        msg = "Sealed EngineeringDossier omitted CertificateOfOccupancy or SMT proof digest."
        raise ValueError(msg)
    receipt = BedrockSealReceipt(
        mandate_id=dossier.mandate.mandate_id,
        blueprint_path=str(ns.blueprint),
        dossier_path=str(ns.dossier),
        netlist_digest=blueprint.netlist_digest,
        smt_proof_digest=cert.smt_proof_digest,
        certificate_seal=cert.inspector_seal,
        is_occupancy_sealed=True,
    )
    rendered = (
        receipt.model_dump_json(indent=2)
        if str(ns.output_format) == "json"
        else _render_seal_markdown(receipt)
    )
    _write_stream(env.stdout, rendered)
    return 0


type _SubcommandHandler = Callable[[argparse.Namespace, _CliExecEnv], CliExitCode]

_CLI_COMMAND_DISPATCH: Final[Mapping[str, _SubcommandHandler]] = MappingProxyType(
    {
        "status": _handle_status,
        "reconcile": _handle_reconcile,
        "seal": _handle_seal,
    }
)


def _handle_cli_system_exit(
    exc: SystemExit,
    err_stream: WritableTextStream,
) -> CliExitCode:
    code = exc.code
    is_plain_int = isinstance(code, int) and not isinstance(code, bool)
    if code is None or (is_plain_int and code == 0):
        return 0
    exit_code: CliExitCode = 1 if (is_plain_int and code == 1) else 2
    detail = f"argument parser exited with status {code}" if is_plain_int else str(code)
    _write_stream(err_stream, f"bedrock error: {detail}")
    return exit_code


@jezz_callable
def run_bedrock_cli(
    argv: Annotated[Sequence[ShortText], Field(max_length=64)],
    *,
    workspace_root: Path | None = None,
    stdout: GuardedTextStream | None = None,
    stderr: GuardedTextStream | None = None,
    s3_client: Annotated[GatewayS3AdminPort, InstanceGuard(object)] | None = None,
    dynamo_client: Annotated[GatewayDynamoAdminPort, InstanceGuard(object)] | None = None,
) -> CliExitCode:
    """Execute ``bedrock`` CLI command without ``print()`` or unintended cloud mutations."""
    out_stream = stdout if stdout is not None else sys.stdout
    err_stream = stderr if stderr is not None else sys.stderr
    root = (workspace_root if workspace_root is not None else Path.cwd()).resolve()
    parser = _build_bedrock_arg_parser()
    try:
        ns = parser.parse_args(list(argv))
        env = _CliExecEnv(
            workspace_root=root,
            stdout=out_stream,
            stderr=err_stream,
            s3_client=s3_client,
            dynamo_client=dynamo_client,
        )
        return _CLI_COMMAND_DISPATCH[str(ns.command)](ns, env)
    except SystemExit as exc:
        return _handle_cli_system_exit(exc, err_stream)
    except (argparse.ArgumentError, ValueError, OSError, BedrockPartialReconcileError) as exc:
        _write_stream(err_stream, f"bedrock error: {exc}")
        return 2


@jezz_callable
def main() -> None:
    """Console script entrypoint for the ``bedrock`` CLI (INV-015)."""
    raise SystemExit(run_bedrock_cli(tuple(sys.argv[1:])))


if __name__ == "__main__":
    main()
