# Phase 2 evaluation result storage

This directory documents where Phase 2 LLM evaluation runs are written. It
contains no generated results by default. The storage implementation lives in
`experiments/llm_evaluation/harness/storage.py`; this milestone stores execution
records only and does not run, score, or rank models.

## Runtime location

Default output is under the Git-ignored `runtime/` tree:

```text
runtime/
└── llm_evaluation/
    └── runs/
        └── <run_id>/
            ├── manifest.json
            └── executions.jsonl
```

The storage root is injectable as a `Path` for tests, so no test writes to the
default runtime directory. Generated run data is not committed.

## Run identity

- **Run fingerprint** (`run-<sha256>`) identifies *configuration*: dataset
  fingerprint, per-model configuration fingerprints, retry policy, and
  harness/schema versions. The same configuration always produces the same
  fingerprint.
- **Run ID** (`run-<timestamp>-<fingerprint fragment>-<random suffix>`) identifies
  *one execution run*. Example: `run-20261210T004500Z-593dafbf-8a31c2`.

A fingerprint is never used as a unique run ID. The random suffix keeps two
identical runs started in the same second distinct. IDs are validated before
they are used as path components, so path traversal is rejected.

## Manifest (`manifest.json`)

One canonical JSON object per run, written atomically. Fields:

| Field | Meaning |
|---|---|
| `storage_schema_version` | Version of this storage format (`1`) |
| `run_id` | Unique run identifier; matches the directory name |
| `run_fingerprint` | Configuration identity from `fingerprint_run()` |
| `dataset_id`, `dataset_version` | Dataset identity |
| `dataset_fingerprint` | Content identity from `fingerprint_dataset()` |
| `repetitions_per_case` | Repetition policy from the dataset |
| `models` | Sanitized provider, model ID, API-key env var name, non-secret settings, and config fingerprint |
| `harness_version`, `record_schema_version` | Code/schema versions used for the run |
| `created_at`, `updated_at` | UTC ISO-8601 timestamps |
| `expected_executions` | `cases × repetitions_per_case × models` |
| `actual_executions` | Number of stored records |
| `counts_by_status` | Counts for `COMPLETED`, `PROVIDER_FAILED`, `PREPARATION_FAILED` |
| `files` | Manifest and JSONL filenames (no absolute paths) |
| `recovery` | Sanitized details of the last trailing-data repair, or `null` |

API key values, raw model outputs, secrets, and absolute machine paths are
never written to the manifest.

## Execution records (`executions.jsonl`)

- UTF-8 text with LF line endings; exactly one canonical JSON object per line.
- Bytes come exclusively from `record_to_json_text()`, so the existing
  allowlist, redaction, and canonical ordering apply unchanged.
- `AdapterResponse.raw_content` is never persisted.
- Each line carries `schema_version`, `run_id`, `execution_id`, dataset/case
  identity, status, attempt/latency/usage data, and either a response, a
  structured result, or a sanitized error.

## Idempotency

`execution_id` is the idempotency key and is already derived from the run ID,
provider, model, configuration fingerprint, case, and repetition.

| Situation | Behavior |
|---|---|
| New execution ID | Append the record |
| Existing ID, identical canonical content | No-op |
| Existing ID, different content | Raise `ConflictingExecutionError` |
| Different execution ID | Append normally |

Content identity is a SHA-256 digest of the canonical serialized record. The
ID index is rebuilt by scanning the JSONL file when a store opens; there is no
separate index file. Cross-run duplicates are allowed because the run ID is
part of execution identity. Existing records are never silently overwritten.

## Crash recovery

On open, the store scans the JSONL file:

1. Complete lines are parsed and validated; invalid JSON or unsupported schema
   versions fail safely and are **not** discarded.
2. A trailing fragment without a terminating newline is treated as an
   incomplete write. It is described by a sanitized `RecoveryInfo` (byte count,
   line number, fixed reason), the file is truncated to the last valid newline,
   and the repaired file is flushed and fsynced.
3. The execution ID index is rebuilt from the valid records only.
4. Manifest execution counts and status summaries are reconciled and written
   atomically, with the sanitized recovery detail recorded.
5. Subsequent appends proceed normally.

Valid preceding records are never discarded as part of recovery.

## Concurrency and durability

- A `threading.Lock` serializes appends and manifest updates for one store, and
  a module-level registry allows **only one live `RunStore` instance per run
  directory** in the current process. Opening or creating a second live
  instance for the same directory is rejected; ownership is released on `close()`
  or context-manager exit.
- **One writer process per run directory.** The registry is process-local;
  cross-process locking is not implemented, so concurrent processes writing the
  same run remain unsupported.
- Appends use append mode, flush, and `os.fsync()` by default. Durability can be
  disabled explicitly with `sync=False` (useful for tests); recovery always
  fsyncs the repaired file.
- If a JSONL append or its manifest update fails, the appended bytes are rolled
  back and synced. If rollback itself fails, the instance blocks further appends
  and must be reopened so recovery can reconcile the files.

## Schema versioning

`storage_schema_version` is `1` and is independent of the execution record
schema version. Readers reject unsupported versions with a sanitized error.
Additive fields are preferred; any semantic change requires a version bump and
a migration decision. `record_schema_version` in the manifest records the
execution record schema used by the run.

## Security and retention

- Storage relies on the existing sanitizing serializer; it does not add a
  second serialization path.
- New files receive best-effort owner-only permissions (`0o600`) where the
  platform supports them. Windows ACLs are not managed.
- Exception messages contain no secret values or raw record content.
- Use synthetic fixtures and temporary directories in tests. Do not write real
  candidate data to evaluation storage without explicit consent.
- Generated runs can grow large (up to 540 records per three-model run). Remove
  obsolete run directories from `runtime/` when they are no longer needed;
  nothing is uploaded automatically.
