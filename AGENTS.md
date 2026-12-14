# `bedrock` — Statutory Workspace Instructions

## Role & Topological Rank
`futileandstupid/bedrock` is a rank-1 domain-agnostic persistence substrate governed by **Permit-and-Contract Engineering (`PCE`)** and **Jezz Software Building Code (`JBC` Edition 1.3)**:
- Zero upward imports from `alloy` or downstream agent/connector repositories.
- Zero hardcoded filesystem paths (`JBC-SEC-006`) or AWS account IDs/bucket names/ARNs (`JBC-SEC-002`). All local roots derive from `ContainedPath` anchors; all credentials resolve via `SecretUriRef` (`pass://`, `keychain://`, `op://`, `env://`) or operator-supplied TOML manifests.

## Compartment Topology (`src/bedrock/`)
- `bedrock/domain` — Frozen Pydantic v2 schemas (`STRICT_FROZEN_CONFIG`), Z3-proved byte/span/timeout/CAS kernels, `SecretUriRef` + `BedrockManifest` parser, and `ArtifactLakePort` / `OperationalStatePort` / `HybridIndexPort` protocols.
- `bedrock/local` — Confined `ContainedPath` CAS filesystem lake and SQLite operational state adapter.
- `bedrock/aws` — AWS S3 `ArtifactLakePort`, DynamoDB on-demand `OperationalStatePort`, and dry-run/apply bootstrap reconciler.
- `bedrock/index` — Local NVMe / `s3://`-backed `LanceDB` hybrid BM25 + vector index adapter.
- `bedrock/gateway` — `bedrock` CLI (`status`, `reconcile [--apply]`, `seal`).

## Statutory Verification Commands
- `uv run ruff check . && uv run ruff format --check . && uv run mypy .`
- `uv run pytest --cov=bedrock --cov-fail-under=92`
- `uv run jezz inspect . && uv run jezz prove . && uv run jezz prove . --symbol clamp_timeout_sec --require-deductive && uv run jezz blueprint . --verify-target blueprint.json`
