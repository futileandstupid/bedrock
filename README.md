# `bedrock` — Content-Addressed Lake, CAS State, & Hybrid Index Substrate

`futileandstupid/bedrock` is the domain-agnostic rank-1 persistence substrate for the `futileandstupid` ecosystem, providing content-addressed object/spill storage (`ArtifactLakePort`), optimistic-CAS operational state & Monty CBOR checkpointing (`OperationalStatePort`), and provenance-closed hybrid BM25 + vector retrieval (`HybridIndexPort`) across local-first (`SQLite` / `ContainedPath` CAS) and cloud (`AWS S3` + `DynamoDB` + `LanceDB`) backends under **Jezz Software Building Code (`JBC` Edition 1.3)**.

## Verification Gates

- `uv run ruff check . && uv run ruff format --check . && uv run mypy .`
- `uv run pytest --cov=bedrock --cov-fail-under=92`
- `uv run jezz inspect . && uv run jezz prove . && uv run jezz blueprint . --verify-target blueprint.json`
