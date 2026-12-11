# Imputation Evaluation (Track 2)

This package covers the imputation track of the MyHeartCounts benchmark. It evaluates how well a method reconstructs artificially masked sensor data across six masking scenarios, on minute-level daily samples of shape `(19 channels × 1440 minutes)`.

Most users should read **Part 1** and call `openmhc.evaluate_imputation` — they never need to import anything from `imputation_evaluation` directly. **Part 2** documents the library internals for developers hacking on the eval pipeline itself.

---

## Part 1 — Using the public API (`openmhc`)

### Minimal example

```python
import openmhc
from openmhc.imputers import MeanImputer

imputer = MeanImputer(version="xs")           # fits itself on the train split in __init__
results = openmhc.evaluate_imputation(
    imputer,
    version="xs",
    masking_scenarios="all",                   # or a list of scenario names
    seed=42,
)
print(results.summary())                       # one row per (scenario, split, channel_group)
results.to_csv("imputation_results.csv")
```

`evaluate_imputation(imputer, version, masking_scenarios="all", data_dir=None, seed=42, *, n_days=1, max_samples=None, num_workers=0, num_eval_workers=1, pin_memory=False, output_dir=None, baseline_errors=None, keep_pairs=False, method_name="custom")` returns an [`ImputationResults`](../openmhc/_results.py) instance. Large benchmark payloads are resolved from `data_dir` first, then `MHC_DATA_DIR`. If neither is provided, the API raises instead of silently falling back to `~/.cache/openmhc/data`. The required `version` argument is cross-checked against the dataset root's `dataset_version.json` marker.

### The `Imputer` protocol

Any object with this method works (duck-typed, no base class required):

```python
def impute(
    self,
    data: np.ndarray,             # (N, 19, 1440) float32, NaN at all missing positions
    observed_mask: np.ndarray,    # (N, 19, 1440), 1 = originally observed, 0 = naturally missing
    target_mask: np.ndarray,      # (N, 19, 1440), 1 = positions to impute (subset of observed_mask)
    *,
    sample_indices: np.ndarray | None = None,   # (N,) split-local indices
    user_ids: list[str] | None = None,
    dates: list[str] | None = None,             # ISO "YYYY-MM-DD"
    day_offsets: np.ndarray | None = None,      # (N, n_days), only for n_days > 1
) -> np.ndarray:                  # (N, 19, T) float32, imputed at target_mask == 1
```

For daily evaluation, `T=1440`. For weekly or other multi-day evaluation, pass `n_days=2` through `n_days=7`; the imputer receives `T = n_days * 1440`, and implementations that declare `day_offsets` receive the per-window calendar-day offsets (`-1` for padded day slots).

The optional keyword-only arguments are introspected from your signature ([adapter at `src/openmhc/_evaluate.py`](../openmhc/_evaluate.py)): three-arg implementations work unchanged, and personalized or calendar-aware methods that declare `user_ids` / `dates` / `sample_indices` / `day_offsets` get them forwarded automatically. The harness never calls a user `fit` method or setup hook — do all setup in `__init__`.

### Built-in reference imputers (`openmhc.imputers`)

| Class | Module | Method |
|---|---|---|
| `MeanImputer` | `mean.py` | Per-channel global mean |
| `ModeImputer` | `mode.py` | Per-channel global mode (rounded) |
| `LinearImputer` | `linear.py` | Linear interpolation between observed anchors per sample/channel; NOCB/LOCF at boundaries |
| `LOCFImputer` | `locf.py` | Last observation carried forward; back-fills the left edge |
| `TemporalMeanImputer` | `temporal_mean.py` | Per-(channel, minute-of-day) mean — captures diurnal pattern |
| `TemporalModeImputer` | `temporal_mode.py` | Per-(channel, minute-of-day) mode |
| `PersonalizedMeanImputer` | `personalized.py` | Per-user per-channel mean, global fallback for unseen users |
| `PersonalizedModeImputer` | `personalized.py` | Per-user per-channel mode, global fallback |
| `PersonalizedTemporalMeanImputer` | `personalized.py` | Per-user diurnal pattern, global fallback |
| `TorchImputer` | `torch_wrapper.py` | Generic wrapper for a pre-trained `torch.nn.Module` (normalization + device + sigmoid for binary channels) |
| `BRITSImputer`, `TimesNetImputer`, `DLinearImputer`, `FEDformerImputer` | `pypots.py` | Wrappers around the published PyPOTS imputation models. Install `pip install 'openmhc[pypots]'`. See [`docs/neural-imputers.md`](../../docs/neural-imputers.md). |
| `LSM2Imputer`, `LSM2WeeklySparseImputer` | `lsm2.py` | Wrappers around the in-house masked-autoencoder ViT for 1D wearables (daily / weekly / weekly-sparse). Install `pip install 'openmhc[lsm2]'`. See [`docs/neural-imputers.md`](../../docs/neural-imputers.md). |
| `BaseImputer` | `_base.py` | Optional base class with channel-statistic helpers |

### Masking scenarios

`openmhc.list_masking_scenarios()` returns all 6 scenario names. They fall into two tiers:

**Tier 1 — Structural (sensor data collection issues)**

| Scenario | Description | Default config |
|---|---|---|
| `random_noise` | Non-overlapping random patches on individual channels. Simulates brief sensor noise or BT drops. | `patch_size=30`, `mask_ratio=0.5` |
| `temporal_slice` | Contiguous time blocks across all channels. Simulates device downtime (showering, charging). | `mask_ratio=0.25`, `min_block=30`, `max_block=60` |
| `signal_slice` | Drop entire channels for the day, either random channels or a whole device group (iPhone / Watch). | `mask_ratio=0.5`, groups `iphone=[0,1,2]`, `watch=[3,4,5,6]` |

**Tier 2 — Semantic (physiologically meaningful periods)**

| Scenario | Description | Applicability |
|---|---|---|
| `sleep_gap` | Mask all channels except the two sleep channels (7, 8) during detected sleep (asleep OR in-bed). | Days with sleep data |
| `workout_gap` | Mask Watch HR + Active Energy (ch 5–6) during detected workouts. | Days with workout data containing valid HR/AE |
| `intensity_failure` | Mask Watch HR + Active Energy when HR exceeds a threshold (default 160 BPM). | Days with high-intensity periods |

### Channels

Names come from `openmhc.SENSOR_CHANNELS`. The order matches column order in tensors.

| Idx | Channel | Type | Unit |
|---|---|---|---|
| 0 | `iphone_steps` | Continuous | steps/min |
| 1 | `iphone_distance` | Continuous | m/min |
| 2 | `iphone_flights` | Continuous | count/min |
| 3 | `watch_steps` | Continuous | steps/min |
| 4 | `watch_distance` | Continuous | m/min |
| 5 | `watch_hr` | Continuous | beats/sec (×60 for bpm) |
| 6 | `watch_energy` | Continuous | cal/min |
| 7 | `sleep_asleep` | Binary | 0 / 1 |
| 8 | `sleep_inbed` | Binary | 0 / 1 |
| 9–18 | `workout_*` (walking, cycling, running, other, mixed_cardio, strength, elliptical, hiit, functional, yoga) | Binary | 0 / 1 |

### Metrics

Computed in `evaluation/metrics.py`.

- **Continuous channels (0–6):** per-channel `rmse`, `mae`, `mse`, plus the normalized variants divided by training std (`normalized_rmse`, `normalized_mae`, `normalized_mse`). Aggregated as `mean_normalized_rmse` / `mean_normalized_mae` / `mean_normalized_mse` under the `"continuous"` group.
- **Binary channels (7–18):** per-channel `balanced_accuracy` and `roc_auc`. Aggregated as `macro_balanced_accuracy` and `macro_roc_auc` under the `"binary"` group.

### Bootstrap (optional)

Confidence intervals / standard errors come from the **paper pipeline's
participant-level cluster bootstrap** (`scripts/paper_results/imputation/bootstrap_imputation_draws.py`,
formulated against the canonical per-method `per_user_errors.parquet` artifact —
see §1 / §8.2 of [`METRICS.md`](METRICS.md)). The public API does **not** run a
bootstrap inline anymore; pairs are always written, the canonical producer
reduces them to per-user errors, and downstream callers feed those errors
through the bootstrap as a separate step. Disable bootstrapping by simply not
running the bootstrap script.

```python
# Public API: point estimates + paired skill scores against a frozen baseline.
results = openmhc.evaluate_imputation(
    my_imputer, version="full",
    output_dir="/tmp/run",
    baseline_errors="src/openmhc/data/baselines/imputation_locf_per_user_errors.parquet",
    method_name="my_method",
)
results.per_user_errors        # DataFrame (also persisted to output_dir/per_user_errors.parquet)
results.skill_scores           # DataFrame (also persisted to output_dir/skill_scores.csv)
results.scenarios              # display metrics (user-macro)
```

For CIs across the resampled cohort, feed the per-method
`per_user_errors.parquet` files into the bootstrap CLI:

```bash
python scripts/paper_results/imputation/bootstrap_imputation_draws.py \
  --per-user-errors-dir <dir of *.parquet> \
  --method-dirs configs/paper/bootstrap_method_dirs.json \
  --output bootstrap_draws.parquet \
  --n-boot 1000 --seed 42 --splits test
```

### Results object

`ImputationResults.scenarios` is `{scenario: {split: {group: {metric: value}}}}`. Useful methods:

- `.summary()` — wide DataFrame, one row per `(scenario, split, channel_group)` with metrics as columns. Filters to the `continuous` / `binary` aggregate groups.
- `.to_dataframe()` — long-format DataFrame including per-channel rows.
- `.to_csv(path)` / `.to_json(path)` — dump full results.
- `.to_submission_yaml(method_name=..., submitter_team=..., code_url=...)` — render the HF-dataset submission packet (`meta.json` sidecar + PR file checklist).

### Custom imputers

If you need access to the training data (to compute statistics, fit a model, etc.), the public helpers stream from the same DataLoader the eval harness uses:

```python
import openmhc

for data, mask in openmhc.iter_train_data(version="xs"):
    # data: (B, 19, 1440) float32, NaN at missing positions
    # mask: (B, 19, 1440) float32, 1 = observed
    ...

# Or any split:
for data, mask in openmhc.iter_split_data("val", version="xs"):
    ...

# Lightweight metadata only (no tensors loaded):
meta = openmhc.load_sample_metadata("test", version="xs")  # [{"sample_idx": 0, "user_id": ..., "date": ...}, ...]
```

All of these require `version="xs"` or `version="full"` and accept `data_dir=` / `seed=` overrides; defaults match `evaluate_imputation`.

---

## Part 1.5 — Reproducible runs via `mhc-impute-eval`

Reach for the CLI (instead of the Python API in Part 1) when you want:

- Composable YAML configs and CLI overrides instead of in-code wiring.
- A timestamped run directory with the resolved config and the loaded release manifest copied in.
- W&B logging out of the box (`wandb=on`).
- Hydra `--multirun` sweeps over methods / scenarios / data subsets.
- SLURM dispatch on Sherlock via the `submitit` launcher.

The CLI is declared in [`pyproject.toml`](../../pyproject.toml) as the
`mhc-impute-eval` console script. Public-API users (`openmhc.evaluate_imputation`)
never touch Hydra.

### Configs

Config presets live at `configs/imputation/` (repo root), composed via the
`defaults:` list in [`configs/imputation/eval.yaml`](../../configs/imputation/eval.yaml):

| Group | Presets | Picks |
|---|---|---|
| `data/` | `default`, `xs` | Data root, batch size, splits, multi-day window |
| `masking/` | `all_six` (default), `sleep_gap_only`, `workout_gap_only`, `random_noise_only` | Which masking scenarios are enabled |
| `method/` | `mean`, `mode`, `linear`, `locf`, `temporal_mean`, `temporal_mode`, `brits`, `timesnet`, `dlinear`, `fedformer`, `lsm2`, `lsm2_weekly_sparse` | Imputation method + arch / runtime kwargs |
| `output/` | `default` | `results_dir`, optional experiment name |
| `evaluation/` | `default` | `eval_splits` (the harness always writes pairs + runs the canonical producer) |
| `visualization/` | `off`, `on` | Visualization toggle (see Known gaps below) |
| `wandb/` | `off`, `on` | W&B logging |

The schema is the dataclass tree in [`config.py`](config.py) (`ImputationEvalConfig`); Hydra validates every override against it.

### Usage

```bash
# Reference imputer — fits on the train split inside its __init__
mhc-impute-eval method=mean

# Paper checkpoint — manifest-bundled release
mhc-impute-eval method=brits method.release_dir=path/to/openmhc-brits-paper/

# Sweep across methods and masking scenarios
mhc-impute-eval --multirun \
  method=brits,timesnet,dlinear,fedformer \
  method.release_dir=releases/${method.type} \
  masking=all_six,sleep_gap_only
```

Common overrides (anything on a dataclass is reachable via dotted keys):

| Override | Effect |
|---|---|
| `data=xs` | Use the small dev subset (downloadable via `openmhc.download_dataset(version="xs")`) |
| `method.device=cuda:0` | Inference device for neural imputers |
| `method.inference_batch_size=128` | Inference batch size for neural imputers |
| `masking=sleep_gap_only` | Restrict to one scenario (faster smoke tests) |
| `wandb=on wandb.tags='[smoke]'` | Log this run to W&B |
| `seed=7` | Override the top-level RNG seed |

### Paper-checkpoint manifests

For neural methods (`brits`, `timesnet`, `dlinear`, `fedformer`, `lsm2`,
`lsm2_weekly_sparse`), the recommended path is `method.release_dir=<dir>`. The
release dir contains an `openmhc_manifest.json` plus the checkpoint and
optional `normalization_stats.json`; the CLI reads the manifest, validates
that `kind` matches the requested method, and reconstructs the model via
`cls.from_release(...)`. The manifest is then copied into the run dir so every
result is traceable to its exact checkpoint + arch. See
[`docs/neural-imputers.md`](../../docs/neural-imputers.md) for the bundle
schema and the `tools/build_manifest.py` packager.

If you don't have a manifest (e.g. a bare PyPOTS file from your own training
run), the inline-arch fallback on each method YAML is consulted instead — see
the comments at the top of [`configs/imputation/method/brits.yaml`](../../configs/imputation/method/brits.yaml)
and [`configs/imputation/method/lsm2.yaml`](../../configs/imputation/method/lsm2.yaml).
Arch fields must match the trained model or PyPOTS's `load()` raises a
size-mismatch error.

### SLURM (Sherlock)

```bash
mhc-impute-eval --multirun hydra/launcher=sherlock_submitit \
  method=brits,timesnet,dlinear,fedformer method.release_dir=releases/${method.type}
```

The `sherlock_submitit` launcher YAML lives in the shared `eval_hydra` package
and is picked up via `hydra.searchpath: [pkg://eval_hydra.configs]` in
`eval.yaml`. Override partition / GPU count on the CLI as usual
(`hydra.launcher.partition=gpu hydra.launcher.gres=gpu:1`).

### Output layout

Single run:

```
${output.results_dir}/<YYYYMMDD_HHMMSS>_<method.type>/
├── results.json              # the run's metrics, JSON-serialized
├── .hydra/                   # resolved config + overrides
└── openmhc_manifest.json     # copied if method.release_dir was used
```

Multirun: subdirs under `${output.results_dir}/multirun/<ts>/<method.type>__<job_num>/`.

### Adding a new method to the CLI

Three edits:

1. **[`src/imputation_evaluation/config.py`](config.py)** — add your method name to the `MethodConfig.type` `Literal[...]`. If it needs hyperparameters, define a small `@dataclass MyMethodConfig` and add a field on `MethodConfig` (mirror `LSM2MethodConfig` / `PyPOTSMethodConfig`).
2. **[`src/imputation_evaluation/hydra/registry.py`](hydra/registry.py)** — register the class in `_REFERENCE_CLASSES` (no checkpoint) or `_PAPER_CHECKPOINT_CLASSES` (uses `ReleaseLoadableMixin.from_release`). For an exotic builder, write a small function that returns `(_ImputerMethodAdapter(imputer), manifest_or_None)`.
3. **`configs/imputation/method/my_method.yaml`**:

   ```yaml
   # @package method
   type: my_method
   # any new fields you added to MethodConfig
   ```

Run with `mhc-impute-eval method=my_method`. The public-API path
(`openmhc.evaluate_imputation(MyImputer(), version="xs")`) keeps working in parallel — the
imputer class itself does not need to know about Hydra.

---

## Part 1.6 — Paper pipeline (optional): cross-method skill scores, average ranks, bootstrap CIs

To reproduce the paper's headline table (skill score vs. LOCF, average rank,
95 % bootstrap CIs) run the three-phase pipeline below. It is fully optional and lives entirely in this
repo — no external dependencies on the private MHC-benchmark scripts.

The full imputation splits (version `full`, `sharable_users_seed42_2026.json`,
post-QA, pre-scenario-applicability) are **3,542 / 622 / 1,777 users** and
**666,175 / 122,107 / 348,580 daily samples** for train / val / test — use
these numbers as a sanity check on the Phase 0 sweep (each method's `pairs/`
tree must enumerate the same test users; scenario-level counts will be lower
where applicability filters bite, e.g. `sleep_gap` only applies to days with
sleep data). Reproduce them from a fresh checkout with
`openmhc.load_sample_metadata(split, version="full")`.

**Estimand (matches Track 3 forecasting, commit `79c8628`).** Skill score
is the paired user-bootstrap form:

```
skill = 1 − exp( mean_tasks( log( clip( geomean_users(e^M_u / e^B_u), 0.01, 100 ) ) ) )
```

with per-user error `e_u = sae_u / n_u` (MAE) for continuous channels and
`e_u = max(1 − AUC_u, 0.005)` (ε-floored 1 − AUC) for binary channels.
Continuous `e_u` is unfloored — the floor only applies to binary so a
perfect-AUC user contributes a finite paired ratio instead of being
dropped by the `baseline > 0` filter. Baseline = LOCF on the same cell.
The paper-pipeline point estimate
(`scripts/paper_results/compute_imputation_paper_metrics.py`, which calls
the canonical producer
[`evaluation/per_user_errors.py::build_per_user_errors`](evaluation/per_user_errors.py))
matches the n_boot=1 bootstrap identity-draw point by construction.
The live `mhc-impute-eval` CLI's `results.json` is also user-macro after
Phase A — the runner uses the same producer downstream from pair writes,
so the published leaderboard numbers and the in-process CLI numbers
agree by construction.

```bash
# Phase 0: sweep all 12 methods (each writes a pairs/ subdir)
mhc-impute-eval --multirun \
  method=mean,mode,locf,linear,temporal_mean,temporal_mode,lsm2,lsm2_weekly_sparse,brits,timesnet,dlinear,fedformer

# Phase 1: paired participant-level bootstrap → bootstrap_draws.parquet
python scripts/paper_results/imputation/bootstrap_imputation_draws.py \
  --method-dirs configs/paper/bootstrap_method_dirs.json \
  --output results/paper/bootstrap_draws.parquet \
  --n-boot 1000 --seed 42 --splits test

# Phase 2: aggregate → 2 sidecar CSVs in results/paper/
python scripts/paper_results/imputation/aggregate_imputation_paper_metrics.py \
  --draws results/paper/bootstrap_draws.parquet \
  --output-dir results/paper/
```

### Phase B fast path — `per_user_errors.parquet` as the canonical intermediate

`per_user_errors.parquet` is the single substrate every downstream
reducer consumes. Schema = `PER_USER_ERRORS_PARQUET_COLUMNS` (see
[`evaluation/bootstrap_skill_rank.py`](evaluation/bootstrap_skill_rank.py)):
`[method, scenario, split, channel, channel_type, subgroup_attr, subgroup_value, user_id, E_per_user]`.
`subgroup_attr` and `subgroup_value` hold the constant `all`; a cohort view is a
membership filter of those rows (see [`METRICS.md`](METRICS.md) §7).

The canonical producer
[`evaluation/per_user_errors.py::build_per_user_errors`](evaluation/per_user_errors.py)
reads one method's `pairs/` directory and emits that method's slice of
the table — same formula as the bootstrap's
`_per_user_errors_for_cell` / `_per_user_collapsed_errors_for_cell`
(continuous = `sae / n`, binary = `1 − AUC` un-floored, collapsed =
nanmean over category channels). Parity vs the on-disk paper artifact
is pinned by `scripts/paper_results/imputation/parity/parity_locf.py`.

**Bootstrap fast path** — Phase 1 can skip the pair re-scan when each
method's per-user errors are already on disk:

```bash
python scripts/paper_results/imputation/bootstrap_imputation_draws.py \
  --method-dirs configs/paper/bootstrap_method_dirs.json \
  --per-user-errors-dir <dir of <method>.parquet files> \
  --output results/paper/bootstrap_draws.parquet \
  --n-boot 1000 --seed 42 --splits test
```

The `--method-dirs` JSON is still required so manifests can rebuild the
canonical user-id union (preserves `boot_idx` ordering against the
legacy pair-based path). Per-method files come from running
`build_per_user_errors` once per method or from the fan-out script
`scripts/paper_results/imputation/parity/produce_per_method_per_user_errors.py`.

**Point-estimate fast path** — same idea, no pair scan:

```bash
python scripts/paper_results/compute_imputation_paper_metrics.py \
  --per-user-errors <dir of <method>.parquet files> \
  --methods locf mean linear brits \
  --output-dir results/paper-fast/
```

`--methods` restricts both the **ranking pool** (ranks are taken
across the selected methods only) and the **skill-score pool** (the
baseline must be in the selection). Omitting `--methods` includes
every parquet found in the directory.

**Public-API integration** — `openmhc.evaluate_imputation` accepts
`output_dir=` / `baseline_errors=` / `keep_pairs=` / `method_name=`
and runs the producer in-process, populating
`ImputationResults.per_user_errors` and `.skill_scores`. See
`src/openmhc/_evaluate.py` for the full surface.

Alternatively, the driver
[`scripts/paper_results/imputation/run_paper_pipeline.py`](../../scripts/paper_results/imputation/run_paper_pipeline.py)
chains all three phases from a single YAML sweep spec
([`configs/paper/sweep_methods.yaml`](../../configs/paper/sweep_methods.yaml)).

### Method-dirs manifest

Phase 1 reads a JSON manifest mapping `{method: pairs_dir}`. The driver emits
it automatically; if you skip the driver, write it yourself:

```json
{
  "locf":  "/abs/path/to/run_dir/pairs",
  "mean":  "/abs/path/to/run_dir/pairs",
  "brits": "/abs/path/to/run_dir/pairs"
}
```

Each `pairs/` directory must contain `manifest_<split>.parquet`,
`channel_stds.npy`, a per-split `fallback_<split>.json` sidecar, and a
per-scenario tree `<scenario>/<split>/pairs_ch{NN}.parquet` — exactly
what [`pair_writer.py`](evaluation/pair_writer.py) writes (pair-writing
is unconditional after Phase A; the producer needs the files for every
downstream reducer).

### Outputs (in `--output-dir`)

| CSV | Columns |
|---|---|
| `skill_scores_bootstrap.csv` | `method, scope, split, n_tasks, mean, se, ci_lo, ci_hi, n_boot` |
| `avg_rankings_bootstrap.csv` | same shape (mean of avg-rank) |

The engine lives in
[`evaluation/bootstrap_skill_rank.py`](evaluation/bootstrap_skill_rank.py)
(per-draw error reconstruction + phase-2 aggregator) with the deterministic
point-flow definitions in
[`evaluation/paper_metrics_core.py`](evaluation/paper_metrics_core.py).

---

## Part 2 — Library internals (`imputation_evaluation/`)

This package is the engine `openmhc.evaluate_imputation` calls. The public surface (the `Imputer` protocol, results object, dataset-path resolution) lives in `openmhc/`; this package contains the masking, evaluation, and I/O machinery.

### Layout (current truth)

```
src/imputation_evaluation/
├── __init__.py
├── config.py                  # All dataclasses (see "Configuration" below)
├── runner.py                  # run_eval() — library entry point
├── data/
│   ├── data_loader.py         # ImputationDataLoader (HF + splits + QA filters)
│   ├── mask_dataset.py        # PyTorch Dataset for parallel mask generation
│   └── splits.py              # User-level split utilities
├── masking/
│   ├── base.py, generator.py  # MaskGenerator protocol, MaskCacheGenerator
│   ├── random_noise.py, temporal_slice.py, signal_slice.py
│   ├── sleep_gap.py, workout_gap.py, intensity_failure.py
│   └── __init__.py            # create_mask_generators(...) registry
├── evaluation/
│   ├── evaluator.py           # ImputationEvaluator (main orchestrator)
│   ├── metrics.py             # compute_scenario_metrics, compute_per_sample_metrics
│   ├── pair_aggregator.py     # Re-aggregate metrics from saved (gt, pred) pairs
│   └── pair_writer.py         # Persist raw pairs to Parquet for offline analysis
└── io/
    ├── writer.py              # results.json / config.yaml writer
    └── wandb_logger.py        # Optional W&B logging
```

The package does **not** contain `methods/` or `visualization/` within `src/imputation_evaluation/`. Hydra config YAMLs live at `configs/imputation/` (repo root); see Part 1.5. The `ImputationMethod` interface that `run_eval` expects is satisfied by the `_ImputerMethodAdapter` at [`src/openmhc/_evaluate.py:586`](../openmhc/_evaluate.py), which bridges from the public `openmhc.Imputer` protocol.

### Library entry point

```python
from imputation_evaluation.runner import run_eval
results: dict = run_eval(cfg, method=adapter)
```

`run_eval(config, method)` ([`runner.py`](runner.py)) does everything `evaluate_imputation` does minus the W&B / disk-writer / visualization side effects:

1. Loads splits via `ImputationDataLoader`.
2. Builds the enabled mask generators via `create_mask_generators(config.masking)`.
3. Generates and caches masks with `MaskCacheGenerator`.
4. Calls `method.fit(train_loader)` (the adapter uses this to accumulate channel stds; user `Imputer`s never see it).
5. Builds eval-only DataLoaders restricted to indices that have at least one applicable mask.
6. Runs `ImputationEvaluator` for val + test, returns a dict.

`method` must satisfy the (internal) `ImputationMethod` interface: `name`, `channel_stds`, `fit(train_loader)`, `impute(data, original_masks, artificial_masks, **kwargs)`. If you're calling `run_eval` from Python with a user `Imputer`, instantiate `_ImputerMethodAdapter` from `openmhc._evaluate` and pass it through.

### Configuration (`config.py`)

All settings live on one root dataclass:

```python
@dataclass
class ImputationEvalConfig:
    seed: int = 42
    data: DataConfig            # daily_hf_dir, splits, batch_size, num_workers, n_days, filters, preprocessing
    masking: MaskingConfig      # mask_seed + per-scenario sub-configs (RandomNoiseConfig, …)
    method: MethodConfig        # type + nested MAE/PyPOTS configs (see Known gaps)
    output: OutputConfig        # results_dir, experiment_name
    evaluation: EvalConfig      # eval_splits (pairs are always written)
    visualization: VisualizationConfig   # see Known gaps — currently no consumer
    wandb: WandbConfig          # optional W&B logging
```

Notable fields a dev would tune:

- `data.daily_hf_dir`, `data.split_file` — point at the dataset and the user-level split JSON.
- `data.max_samples_per_split` — fast smoke runs.
- `data.num_workers`, `data.num_eval_workers`, `data.num_eval_dl_workers` — see "Performance" below.
- `data.n_days` — multi-day context window (1–7). Defaults to 1. When
  `n_days > 1`, the loader groups each user's days chronologically into
  non-overlapping `n_days`-day windows (left-padded with NaN-filled day
  slots when a user's final group is incomplete), and the imputer
  receives tensors of shape `(B, 19, n_days * 1440)` instead of
  `(B, 19, 1440)`. The evaluator also forwards a `day_offsets` kwarg
  (per-window int64 array of calendar-day deltas from the first
  non-padded day, with `-1` for padded slots) to any imputer that
  declares it in its `impute()` signature — used by calendar-aware
  models like `LSM2WeeklySparseImputer` (RoPE day embeddings). Imputers
  that don't declare `day_offsets` are silently skipped (see the
  inspector at `src/openmhc/_evaluate.py:843`), so daily models are
  unaffected.
- `masking.mask_seed` — controls the RNG used by every scenario.
- `masking.masks_file` — directory containing precomputed `val/<scenario>.npz`
  and `test/<scenario>.npz` files. For released Full evaluations, set it to
  `<dataset_root>/imputation/masks/sharable_users_seed42_2026_max91d/`; for XS,
  use `sharable_users_seed42_2026_xs/` under the same `imputation/masks/` parent.
  Use masks from the matching dataset release and date variant. The runner
  checks participant/date alignment before fitting. The public API selects
  these paths automatically for Full and for XS with `seed=42` and no sample
  limit; direct Hydra CLI runs must
  supply `+masking.masks_file=...` to reuse the released masks.

Per-scenario knobs are on the matching sub-config in `MaskingConfig` (`random_noise.patch_size`, `temporal_slice.min_block_size`, `intensity_failure.hr_threshold`, etc.) — see the defaults table in Part 1.

### Adding a masking scenario

1. Create a file in `masking/` implementing the protocol from `masking/base.py`:

   ```python
   from .base import MaskResult

   class MyNewMask:
       @property
       def name(self) -> str:
           return "my_new_mask"

       def generate(self, data, original_mask, rng):
           # data: (19, 1440); original_mask: (19, 1440) with 1=valid
           artificial_mask = np.zeros_like(original_mask)
           # ... fill in your logic ...
           # INVARIANT: artificial_mask can only be 1 where original_mask is 1.
           return MaskResult(artificial_mask=artificial_mask, applicable=True)
   ```

2. Add a config dataclass in `config.py` and a field on `MaskingConfig`.
3. Register the constructor in `masking/__init__.py:create_mask_generators`.
4. Add the scenario name to `openmhc._constants.MASKING_SCENARIOS` and toggle it in `openmhc._evaluate.evaluate_imputation` so it's reachable from the public API.

### Performance & memory

- **Bit-packed masks (32× compression).** Stored once per scenario; only the slice needed for the current batch is unpacked inside each worker (see `data/mask_dataset.py`).
- **Batch-by-batch eval.** Each batch is loaded once and run through all enabled scenarios before the next batch loads — minimizes DataLoader overhead.
- **`num_workers`** — DataLoader prefetching for data loading, mask generation, and `method.fit`.
- **`num_eval_workers`** — `ProcessPoolExecutor` for batch-level eval parallelism. Each worker handles all scenarios for its batch; memory scales with `num_eval_workers × batch_size`, not dataset size.
- **`num_eval_dl_workers`** — DataLoader workers used during eval; decouples from `num_workers` so prefetching can overlap with parallel evaluation.
- **Incremental statistics.** `_ImputerMethodAdapter.fit` accumulates per-channel stds in a single pass, never materializing the full train tensor.
- **Precision.** float32 inputs; continuous accumulators use float64 for stability; binary storage uses int8 (gt) + float16 (pred).

### Known gaps

These are real issues in the published code; documenting honestly rather than papering over.

- **`VisualizationConfig` is dead code.** It's defined in `config.py:236` and accepted by `run_eval`, but the `visualization/` package that would consume it was not published. Setting `visualization.enabled = True` has no effect today. Plot your own results from the saved Parquet pairs (`pair_writer.py`) if you need qualitative inspection.
- **`MethodConfig.type` literal includes `"lsm2"`, `"lsm2_weekly_sparse"`, and `"pypots"`** (LSM2 was formerly called MAE in the private companion repo). The matching imputer wrappers ship in `openmhc.imputers` (`LSM2Imputer`, `LSM2WeeklySparseImputer`, `BRITSImputer` / `TimesNetImputer` / `DLinearImputer` / `FEDformerImputer`). For other neural imputers, use `openmhc.imputers.TorchImputer` with your own `torch.nn.Module`.
- **Dangling type-only imports.** `runner.py:31` and `evaluation/evaluator.py:32` reference `imputation_evaluation.methods.base.ImputationMethod` under `TYPE_CHECKING`. The module doesn't exist; nothing breaks at runtime, but static type-checkers will complain. A future cleanup should either restore the protocol module or replace it with a `typing.Protocol` defined locally.
