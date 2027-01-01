# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Backfilled from git history 2026-09-06 — this project had no changelog until
now, so entries before that date are reconstructed from commit messages
rather than written at release time.

## [Unreleased]

## [0.6.1] - 2027-01-01

### Added
- `server.json` and an ownership line in the README, for the official MCP registry.

## [0.6.0] - 2027-01-01

### Added
- `proxyml_check_fidelity` counts rows holding a category the surrogate was not trained with (`unseen_categories`) and
  warns, naming the column but not the value.

## [0.5.0] - 2027-01-01

### Added
- `proxyml_check_fidelity`: measures how often a surrogate agrees with your model on your own rows, from a CSV with a
  column of the model's predictions. It runs locally, and the assistant gets totals, never values from the file.

## [0.4.0] - 2027-01-01

### Added
- Local explanations return `direction`, which says what the sign of a contribution means and names the classes. The tool
  descriptions ask the assistant to read it before describing an effect.

## [0.3.1] - 2026-12-31

### Fixed
- Schema inference refuses columns without any values and columns with infinite values, naming all of them, instead of
  failing later at upload with an unrelated message.

## [0.3.0] - 2026-12-31

### Changed
- Requires proxyml-core 0.6.0.

### Fixed
- `proxyml_infer_schema` no longer treats every small integer column as a count: ratings and 0/1 flags become
  `categorical_ordinal`, years and scores `continuous`. Regenerate the schema and retrain to benefit.
- Statistics are no longer rounded to 6 decimals, which gave tiny-valued features a spread of 0 and could make the
  probabilities of columns with many categories fail validation.
- Predictions, explanations and counterfactuals return an error for NaN, infinite values and negative counts.

## [0.2.0] - 2026-12-28

### Changed
- Predict, explain and counterfactual tools, and `proxyml_synthesize_data` with `instance`, now run on this machine.
  The values you pass are no longer sent to the server.
  Counterfactuals are solved directly; `n_neighbors` and `perturbation_scale` are ignored.
  A regression point target may find nothing. With `instance`, synthesis returns variations of that row only.
  `outlier_score` has a new definition. Requires `proxyml-core>=0.5.0`.

### Fixed
- `proxyml_infer_schema` typed every integer column as a count; widely spread or negative integers are now continuous.
- Boolean categories are written as "true"/"false", matching the server.
- `proxyml_detect_drift` returns an error result instead of raising.

## [0.1.14] - 2026-11-30

### Added
- `proxyml_synthesize_data` takes `perturbation_scale` (with `instance`): widen the local perturbations when the model is so confident near the instance that every neighbour gets the same prediction. Matches `synthesize_data(sample=, perturbation_scale=)` in `proxyml` 0.15.0.

## [0.1.13] - 2026-11-27

### Changed
- `proxyml_check_data_drift` now refuses (with an explanatory error, and without
  sending anything) when the model has array features (embeddings etc.): a CSV
  cannot carry vectors, so the check would report them as changed. Use the
  `proxyml` SDK's `check_data_drift()` for those models. Models with array
  features otherwise work: pass `null` in an array feature's slot of any
  instance; the server rejects vector values.

## [0.1.12] - 2026-11-26

### Changed
- `proxyml_check_data_drift` now fetches the model's schema and summarizes the
  CSV using its column types, so hand-tuned (ordinal) types no longer raise
  false `type_changed` findings. Values that do not fit the model's type are
  still reported as a type change. If the schema cannot be fetched it falls
  back to dtype inference as before. New `align_to_model=False` turns this
  off. It makes one extra GET per check.

### Added
- `proxyml_put_schema` documents an optional top-level `source` (`"data"` or
  `"hand_written"`), recorded with models trained on the schema and reported as
  `baseline_source` on drift checks (needs a server with schema provenance,
  alposit 0.6.0+; older servers ignore it). `proxyml_infer_schema` explains
  when to set it.

## [0.1.11] - 2026-11-25

### Added
- `proxyml_delete_data_drift_check`: delete one stored data drift verdict
  (alposit 0.5.2+).

## [0.1.10] - 2026-11-25

### Added
- `proxyml_infer_schema` returns `n_samples` (the CSV's row count). Passed
  through `proxyml_put_schema` it is recorded with the schema, and data-drift
  checks default their baseline size to it (alposit 0.4.0+; older servers
  ignore it).

## [0.1.9] - 2026-11-24

### Added
- `proxyml_check_data_drift`, `proxyml_list_data_drift_checks` and
  `proxyml_get_data_drift_check`: wrap alposit's
  `/surrogate/{model_id}/data-drift` endpoints (alposit 0.3.0+). The CSV is
  summarized locally and only statistics plus the row count are sent. Not to
  be confused with `proxyml_detect_drift`, which compares two model versions.

## [0.1.8] - 2026-11-23

### Added
- `proxyml_upload_challenger` and `proxyml_get_challenger_summary`: wrap
  alposit's `/ci/challenger` and `/ci/challenger/summary` (the same
  endpoints proxyml 0.10.0's `upload_challenger()`/`get_challenger_summary()`
  use), so a `proxyml_train_challenger` payload can be uploaded and its
  result read back without leaving MCP. They authenticate with a
  project-scoped CI token (`ci_token` argument or `PROXYML_CI_TOKEN`) sent
  as `X-CI-Token`; the account-wide `PROXYML_API_KEY` is deliberately not
  sent. Neither needs the `challenger` extra or the proxyml SDK.

### Fixed
- Capped the `mcp` dependency at `<2`. This server uses
  `mcp.server.fastmcp.FastMCP`, which mcp 2.x renamed, so an unpinned fresh
  install failed on import with `No module named 'mcp.server.fastmcp'`.

## [0.1.7] - 2026-08-02

### Added
- `proxyml_score_champion` now returns a `data_fingerprint` (a hash of
  `labels`) alongside its metrics. `proxyml_train_challenger` and
  `proxyml_score_champion` are two independent tool calls with no shared
  state, so there was previously no way to carry proxyml 0.8.0's
  champion/challenger data-consistency fingerprint through a manually
  merged upload when scoring is done via this decoupled path. Requires
  `proxyml[local]>=0.8.0`.

## [0.1.6] - 2026-08-01

### Changed
- `proxyml_train_challenger`/`run_challenger()` now delegate NaN-target
  handling to proxyml 0.6.0's `train_auto_challenger()` instead of a local
  workaround — rows with a missing target are dropped before training, the
  CV split, and champion scoring, and the champion is guaranteed to be
  evaluated on the same labeled population as the challenger (via a new
  `champion_predictions` param aligned to the same pre-drop rows).
  `champion_labels` is dropped from `proxyml_train_challenger`'s signature
  since champion labels are always `target_col` itself now; the response
  and `upload_payload` gain `n_samples_total`, `n_samples_dropped_unlabeled`,
  and `population_note`. Bumps the `challenger` extra's pin to
  `proxyml[local]>=0.6.0`.

## [0.1.5] - 2026-08-01

### Added
- Local challenger model training tools: `proxyml_train_challenger` and
  `proxyml_score_champion`, wrapping the SDK's `proxyml.local` module
  (`train_auto_challenger`, `score_champion`, `to_challenger_upload`) to
  train and score entirely in-process, returning an upload-ready JSON
  payload for the user to submit via the ProxyML dashboard themselves. The
  governance upload endpoints are intentionally not wired up directly —
  they require an interactive email-magic-link auth flow with no static
  token this server could use headlessly. Gated behind a new optional
  `challenger` extra (`proxyml[local]`) to keep scikit-learn/scipy out of
  the default install.

## [0.1.4] - 2026-05-25

### Changed
- `schema_name` is now a required argument on `proxyml_get_schema`,
  `proxyml_put_schema`, `proxyml_synthesize_data`, and
  `proxyml_train_surrogate` — dropped the `"default"` default, since it let
  an LLM silently route to the wrong schema with no error to recover from.
  `proxyml_synthesize_data` reorders `schema_name` to be the first
  parameter, since the remaining parameters have defaults and Python
  requires non-default arguments to precede default ones.

### Documentation
- Documented the `uv`/`uvx` prerequisite in the README's installation
  instructions.

## [0.1.3] - 2026-05-14

### Added
- 8 tools added to cover the full API surface that had gone undocumented
  and unimplemented in the server: `proxyml_list_schemas`,
  `proxyml_delete_schema`, `proxyml_get_model_schema`,
  `proxyml_update_surrogate`, `proxyml_delete_surrogate`, `proxyml_predict`,
  `proxyml_find_counterfactuals`, and `proxyml_health_check` (the last
  bypasses the authenticated client entirely — no auth header, no quota
  charge).
- Security & permissions section in the README, documenting what the
  server can access and what is sent to ProxyML's servers.

### Fixed
- Raised the client timeout from 60s to 120s to match the server-side
  training budget.
- Replaced bare `raise_for_status()` calls throughout with the `_result()`
  helper, so a failed request returns a structured
  `{"error": True, "status_code": ..., "detail": ...}` dict — surfacing the
  API's own error detail (training-timeout codes, validation messages,
  etc.) to the calling agent instead of an unhandled `httpx` exception.
- `proxyml_infer_schema` now checks that `csv_path` exists before handing
  it to pandas, instead of letting pandas raise its own less-actionable
  error.
- `schema.py`'s schema inference now warns when `immutable_cols` contains
  a name absent from the DataFrame.

## [0.1.2] - 2026-05-11

### Fixed
- Corrected the license and author email in `pyproject.toml`.

## [0.1.1] - 2026-05-11

### Added
- PyPI packaging metadata: readme, license, authors, keywords, classifiers,
  and project URLs.
- `proxyml_predict_batch` tool, plus a "dev model validation without
  production data" workflow example in the README.
- `proxyml_get_usage`, `proxyml_export_surrogate`, and
  `proxyml_explain_local_batch` tools.
- `proxyml_detect_drift` tool (wraps `explain/diff` with coefficient and
  fidelity thresholds for a structured CI/CD pass/fail), plus agentic
  workflow documentation in the README.
- Schema inference tests.
- Drift-interpretation logic extracted into its own module with its own
  test coverage, plus two more README workflow examples.
- MIT license.
- Claude Code `mcp add-json` install instructions in the README; removed a
  stray `PROXYML_BASE_URL` reference that didn't apply to the documented
  install path.

## [0.1.0] - 2026-05-11

### Added
- Initial MCP server scaffold for ProxyML: `proxyml_infer_schema` (local
  CSV → feature schema, no data sent to the server), `proxyml_get_schema`,
  `proxyml_put_schema`, `proxyml_synthesize_data`, `proxyml_train_surrogate`,
  `proxyml_list_surrogates`, `proxyml_get_summary`, `proxyml_explain_local`,
  `proxyml_find_counterfactual`, and `proxyml_diff_models`.
- Initial README with setup and usage instructions.
