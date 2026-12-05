# OpenMHC: Accelerating the Science of Wearable Foundation Models

[![Project Page](https://img.shields.io/badge/Project%20Page-MyHeartCounts-1f883d?logo=googlechrome&style=flat-square)](https://myheartcounts.stanford.edu/)
[![Benchmark](https://img.shields.io/badge/HuggingFace-Benchmark-ffd21e?style=flat-square&logo=huggingface)](https://myheartcounts-openmhc.hf.space)
[![Models](https://img.shields.io/badge/HuggingFace-Models-ffd21e?style=flat-square&logo=huggingface)](https://huggingface.co/MyHeartCounts/models)
[![Dataset](https://img.shields.io/badge/Dataset-Upon%20paper%20acceptance-lightgrey?style=flat-square)](DATASET.md)
[![arXiv](https://img.shields.io/badge/arXiv-2607.16235-b31b1b?style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2607.16235)

![OpenMHC overview](figures/figure_1_final.png)

![OpenMHC dataset variables and participant profiles](figures/figure_2_final.png)

This is the official public repository and package of OpenMHC, which includes the evaluation harnesses to recreate the public leaderboards, contains a public API to run your own methods on the benchmark and create results files that can be submitted (see below for more details). The repo also comes with reference implementations of models presented in the OpenMHC paper, including reimplementations/adaptations of Google's LSM2 and Apple's WBM. 
The research-grade codebased can be found here https://github.com/NarayanSchuetz/OpenMHC (particularly relevant for training infra, until we ported that properly).

What can this repository and the OpenMHC dataset be useful for?
- Experiment on the, to-date, largest broadly accessible mobile/wearable health dataset. This space is vastly underexplored in the AI/ML world and will allow for many valuable contributions that could affect millions of users one day.
- Leverage our pre-trained wearable foundation models on your own datasets (this could be from research or your own Apple HealthKit exports - we are working on adaptors for the latter but Claude/Codex can likely help prior to that), or pre-train you models on our large-scale dataset.
- Evaluate your own new method/model on our benchmark tasks, spanning dense downstream prediction across >30 tasks, 24h wearable data forecasting, a single day/multi-day minute level imputation and submit them to be displayed on the official leaderboard
- Augment your own datasets, in mobile/wearable health studies we are often limite to small disease cohorts, OpenMHC can give you access to larger numbers of subjects to compare to.


- **Dataset:** see [DATASET.md](DATASET.md)
- **NeurIPS 2026 artifact versions:** see the [recorded Hugging Face revisions and loading instructions](releases/neurips-2026/README.md).

## Intended Use

**Intended use:** research, methodological comparison, and reproduction of the OpenMHC benchmark.

**Out of scope:** diagnosis, screening, prognosis, prospective risk prediction, clinical decision support, or any other medical decision-making. OpenMHC's medical condition labels are self-reported and have no diagnosis dates, and benchmark performance does not establish clinical utility. Any diagnostic, prognostic, or screening claim requires independent validation using temporally aligned, clinically adjudicated outcomes in the target population.

## Release Plan

- [ ] Release OpenMHC dataset (upon paper acceptance)
- [ ] Release Apple HealthKit export adaptor, so people can directly run our models on their data (Estimated: July-September)
- [ ] Release examples on how to run our-pretrained models on individual dataset samples (Estimated: July-August)
- [ ] Release cleaned-up training infrastructure here (Estimated: July-August)
- [x] Release model checkpoints on Hugging Face
- [x] Release benchmark Hugging Face Space
- [x] Release evaluation code
- [x] Release paper on arXiv

## Install

```bash
git clone https://github.com/AshleyLab/myheartcounts-dataset.git
cd myheartcounts-dataset

conda create -n openmhc python=3.10 -y
conda activate openmhc
pip install -e ".[all]"
```

OpenMHC requires Python 3.10 or newer. The base install supports the public API
and core evaluation code; `.[all]` adds optional model wrappers, Hugging Face
bundle downloads, Hydra CLIs, and W&B logging. Use `pip install -e ".[all,dev]"`
for contributor tooling.

The Toto forecaster (`.[toto]`) is the one exception to `.[all]`: it pins an old,
incompatible dependency stack and must be installed in its own environment — see
[docs/install.md](docs/install.md#extras).

Install OpenMHC in an isolated environment. Some evaluation engines use generic
top-level package names that can collide with private/internal benchmark repos if
both are installed into the same Python environment.

See [docs/install.md](docs/install.md) for the full install guide, optional
extras, virtualenv setup, Sherlock setup, and verification commands.

## Dataset Setup

The dataset is hosted separately from this code repository on Harvard Dataverse
and will be made available to all qualified researchers free of charge upon
acceptance of the paper. Download it into its own root directory and pass the
version explicitly when evaluating:

```python
import openmhc

openmhc.download_dataset(version="xs", dest="~/.cache/openmhc/data-xs")
```

Then either pass `data_dir=` to each evaluation call or set `MHC_DATA_DIR`:

```bash
export MHC_DATA_DIR=~/.cache/openmhc/data-xs
```

Every dataset root must contain `dataset_version.json`. `download_dataset`
preserves the packaged marker, and the evaluation API cross-checks it against the
`version=` argument so an `xs` run cannot accidentally score against a full-data
root, or vice versa.

See [DATASET.md](DATASET.md) for Dataverse details, manual setup, directory
layout, and Data Use Agreement terms.

## OpenMHC Benchmark Quickstart
If you want to run your own models on the OpenMHC benchmark, follow the quickstart guides below.

Models implement small protocols; no inheritance is required. All evaluation
entry points require `version="xs"` or `version="full"` and resolve large data
payloads from `data_dir=` or `MHC_DATA_DIR`.

### Track 1 - Downstream Predictions

Implement a `Method` with `predict(data)` and, for trainable methods,
`fit(data, labels, task_type)`. Each `data` item is one participant's eligible
daily segments with shape `(n_days, 24, 38)`: channels 0-18 are raw sensor
values with NaN at missing positions, and channels 19-37 are missingness masks.

```python
import numpy as np
import openmhc

class MeanPoolMethod:
    def _encode(self, data: np.ndarray) -> np.ndarray:
        # data: (n_days, 24, 38) — one participant's eligible days
        # (channels 0-18 raw values with NaN at missing, 19-37 the mask).
        x = np.nan_to_num(data).reshape(-1, 38)
        return np.concatenate([x.mean(0), x.std(0)])

    def fit(self, data, labels, task_type):
        emb = np.stack([self._encode(x) for x in data])
        self._probe = openmhc.LinearProbe(task_type).fit(emb, labels)

    def predict(self, data):
        return self._probe.predict(np.stack([self._encode(x) for x in data]))

results = openmhc.evaluate_prediction(MeanPoolMethod(), version="xs")
print(results.summary())
```

`predict` is the only required method; `fit` is optional — a zero-shot / pretrained
model omits it and is scored as-is.

For reproducible runs (config provenance, sweeps, cluster dispatch), the
`mhc-downstream-eval` Hydra CLI runs the bundled baselines from composable configs
at `configs/downstream/`:

```bash
mhc-downstream-eval method=xgboost
mhc-downstream-eval --multirun method=linear,lsm2,xgboost
```

The full Track-1 guide (data contract, baselines, CLI, paper reproduction) is in
[`src/downstream_evaluation/README.md`](src/downstream_evaluation/README.md).

### Track 2A: Imputation

Implement `impute(data, observed_mask, target_mask) -> imputed_data`, where
`data` has shape `(N, 19, T)`, `T=1440` for daily evaluation by default, and
artificially masked cells are marked by `target_mask == 1`.

```python
import numpy as np
import openmhc


class ZeroImputer:
    def impute(self, data, observed_mask, target_mask):
        out = data.copy()
        out[target_mask == 1] = 0.0
        return out.astype(np.float32, copy=False)


results = openmhc.evaluate_imputation(ZeroImputer(), version="xs")
print(results.summary())
```

The harness only calls `impute`; custom methods should load checkpoints,
compute training statistics, or build per-user state before evaluation, usually
in `__init__`. Optional keyword-only metadata is forwarded only when declared in
the imputer signature: `sample_indices`, `user_ids`, `dates`, and `day_offsets`
for multi-day windows. Use `n_days=7` for weekly imputers, `max_samples=` for
smoke runs, and `output_dir=` / `baseline_errors=` when you need
`per_user_errors.parquet` and paired skill scores.

Reference methods are available from `openmhc.imputers`:

```python
from openmhc.imputers import LOCFImputer, MeanImputer

mean = MeanImputer(version="xs")
locf = LOCFImputer(version="xs")
```

Trained neural imputer wrappers can load local or Hugging Face release bundles:

```python
from openmhc.imputers import LSM2Imputer

imputer = LSM2Imputer.from_release("path/to/openmhc-lsm2-daily/")
```

Use `mhc-impute-eval` for reproducible config-driven runs:

```bash
mhc-impute-eval method=mean data=xs
mhc-impute-eval --multirun method=locf,mean,temporal_mean masking=all_six
```

See [src/imputation_evaluation/README.md](src/imputation_evaluation/README.md)
and [docs/neural-imputers.md](docs/neural-imputers.md) for method contracts,
release bundle format, metrics, and SLURM workflows.

### Track 2B: Forecasting

Implement `predict(history, horizon) -> forecast`, where `history` has shape
`(n_channels, history_length)` and the return value has shape
`(n_channels, horizon)`.

```python
import numpy as np
import openmhc


class LastValueForecaster:
    def predict(self, history: np.ndarray, horizon: int) -> np.ndarray:
        last = np.nan_to_num(history[:, -1:], nan=0.0)
        return np.tile(last, (1, horizon)).astype(np.float32)


results = openmhc.evaluate_forecasting(
    LastValueForecaster(),
    version="xs",
    forecasting_length=24,
    max_samples=10,
)
print(results.summary())
```

Reference forecasting wrappers live in `openmhc.forecasters`, and
`mhc-forecast-eval` provides the config-driven evaluation path:

```bash
MHC_DATA_DIR=~/.cache/openmhc/data-xs mhc-forecast-eval model=seasonal_naive
mhc-forecast-eval --multirun model=seasonal_naive,autoARIMA,autoETS
```

See
[src/forecasting_evaluation/README.md](src/forecasting_evaluation/README.md)
and [docs/neural-forecasters.md](docs/neural-forecasters.md) for forecasting
data contracts, model configs, offline metrics, release checkpoints, and
cluster dispatch.

Notebook walkthroughs are available at
[notebooks/quickstart_benchmark.ipynb](notebooks/quickstart_benchmark.ipynb)
(end-to-end benchmark evaluation) and
[notebooks/example_lsm2_representation_extraction.ipynb](notebooks/example_lsm2_representation_extraction.ipynb)
(extracting learned representations from the pretrained LSM2 daily encoder).

## Public API

The main package exports:

| API | Purpose |
|---|---|
| `openmhc.evaluate_prediction` | Evaluate a `Method` on outcome-prediction tasks |
| `openmhc.evaluate_imputation` | Evaluate an `Imputer` across masking scenarios |
| `openmhc.evaluate_forecasting` | Evaluate a `Forecaster` on hourly forecasting windows |
| `openmhc.download_dataset` | Download a public dataset release from Dataverse |
| `openmhc.data_dir` | Resolve an explicit dataset root or `MHC_DATA_DIR` |
| `openmhc.write_dataset_marker` | Backfill `dataset_version.json` for manual dataset roots |
| `openmhc.iter_train_data` / `iter_split_data` | Iterate sensor data for custom methods |
| `openmhc.list_tasks` | List outcome-prediction labels |
| `openmhc.list_masking_scenarios` | List imputation masking scenarios |
| `openmhc.SENSOR_CHANNELS` | Ordered sensor-channel names |

Result objects provide `summary()`, `to_dataframe()`, `to_csv()`, `to_json()`,
and `to_submission_yaml(...)`.

## Submit to the Leaderboard

Submissions are pull requests on the Hugging Face leaderboard dataset
[`MyHeartCounts/OpenMHC-leaderboard-data`](https://huggingface.co/datasets/MyHeartCounts/OpenMHC-leaderboard-data).
A submission adds two files under the track's subdirectory:

- `<track>/<method>.parquet` — the per-user substrate from your evaluation run,
  written when you pass `output_dir=` and `method_name="<method>"` to the
  evaluate function (Track 1: per-user prediction pairs from
  `evaluate_prediction`; Track 2: `per_user_errors.parquet` from
  `evaluate_imputation`). The `method_name` sets the parquet's `method` column and
  **must match the `<method>` filename stem** — the leaderboard groups submissions
  by that column, so an unset name collides with other submissions.
- `<track>/<method>.meta.json` — the display sidecar
  (`display_name`, `type`, `submitter`, `subtrack`).

All three tracks are live, each under its own subdir with a per-user substrate:
`downstream/` (Track 1 — per-user prediction *pairs* from `evaluate_prediction`),
`imputation/` (Track 2 — per-user errors from `evaluate_imputation`), and
`forecasting/` (Track 3 — per-user metric values from `evaluate_forecasting`). Each
track's substrate columns and dtypes are documented in
`tools/leaderboard_docs/<track>/SCHEMA.md`.

`to_submission_yaml` renders the `meta.json` block plus the PR file checklist so
you don't hand-write the sidecar:

```python
packet = results.to_submission_yaml(
    method_name="My Method",
    submitter_team="Stanford CS",
    code_url="https://github.com/...",
    paper_url="https://arxiv.org/abs/...",
)
print(packet)
```

Note the two distinct `method_name` arguments: the one above is the **display
label** rendered in `meta.json` and can be free-form (`"My Method"`). The one you
pass to the `evaluate_*` call (`method_name=`) sets the parquet's `method` column
and **must equal the `<method>` filename stem** the leaderboard groups by.

Lay the two files out under the track subdirectory and open the PR with the
Hugging Face Hub client (`pip install -e ".[hf]"`):

```python
from huggingface_hub import HfApi

# Lay the two files out under the track subdir — e.g. a Track-1 (downstream) submission:
#   my_submission/downstream/<method>.parquet
#   my_submission/downstream/<method>.meta.json
# (Track 2 uses imputation/, Track 3 uses forecasting/.)
HfApi().upload_folder(
    repo_id="MyHeartCounts/OpenMHC-leaderboard-data",
    repo_type="dataset",
    folder_path="my_submission",
    create_pr=True,
    commit_message="Add <method> to the downstream leaderboard",
)
```

The call returns a PR URL. (You can also drag the files into the dataset's
"Community → New pull request" page on the Hub.)

Public submissions must use the standard evaluation protocol for the selected
track, including the canonical dataset version, split file, masking or
forecasting configuration, and label-validity criterion.

Maintainers compute leaderboard-level skill scores and
average ranks from the submitted substrate during ingestion. Track 1 is scored
against the linear-probe baseline, Track 2 against LOCF, and Track 3 against
Seasonal Naive. See
[`tools/leaderboard_docs/downstream/SCHEMA.md`](tools/leaderboard_docs/downstream/SCHEMA.md)
and
[`tools/leaderboard_docs/imputation/SCHEMA.md`](tools/leaderboard_docs/imputation/SCHEMA.md)
for the Track 1 / Track 2 per-method substrate columns and dtypes, and
`tools/upload_leaderboard_substrate.py` for the maintainer upload path.

## Repo Layout

| Path | What's there |
|---|---|
| `src/openmhc/` | Public API, result containers, protocol definitions, dataset helpers |
| `src/openmhc/imputers/` | Reference imputation methods and release-bundle wrappers |
| `src/openmhc/forecasters/` | Reference forecasting wrappers and release-bundle loaders |
| `src/downstream_evaluation/` | Outcome-prediction internals: linear probes, windows, metrics |
| `src/imputation_evaluation/` | Imputation internals: masks, evaluation loop, metrics |
| `src/imputation_training/` | Imputation training pipeline and `mhc-impute-train` |
| `src/forecasting_evaluation/` | Forecasting internals: sample index, metrics, writers |
| `src/forecasting_training/` | Forecasting training pipeline and `mhc-forecast-train` |
| `src/labels/`, `src/context/`, `src/devices/` | Metadata APIs for labels, context variables, and device resolution |
| `configs/` | Hydra configs for evaluation, training, sweeps, and output layout |
| `jobs/` | SLURM wrappers for Sherlock and SC cluster runs |
| `tools/` and `scripts/` | Release, leaderboard, parity, and paper-result utilities |
| `data/labels/` | Benchmark feature exclusions and historical survey documentation |
| `notebooks/quickstart_benchmark.ipynb` | End-to-end benchmark example notebook |
| `notebooks/example_lsm2_representation_extraction.ipynb` | Extract representations from the pretrained LSM2 daily encoder |
| `tools/leaderboard_docs/` | Docs mirrored into the HF leaderboard dataset repo |

Participant data and precomputed imputation masks are not tracked in this repository.
Masks belong under `<dataset_root>/imputation/masks/`. See
[DATASET.md](DATASET.md) for access requirements, download instructions and expected layout.

## Citation

We recommend citing [version 4 of the OpenMHC paper on arXiv](https://arxiv.org/abs/2607.16235v4). [Download BibTeX](CITATION.bib).

```bibtex
@misc{schuetz2026openmhc,
      title={OpenMHC: Accelerating the Science of Wearable Foundation Models},
      author={Narayan Schuetz and Yuze Bai and Lianggang Pan and Edgar Eggert and Favour Nerrise and Juan Delgado-SanMartin and Max Rosenblattl and Milana Gurbanova and Mohammad Asadi and Anders Johnson and Steven G. Hershman and Paul Schmiedmayer and Dennis Wang and Allan Lawrie and Daniel Seung Kim and Xin Liu and Akshay Paruchuri and Ehsan Adeli and Euan A. Ashley and Kelly W. Zhang},
      year={2026},
      eprint={2607.16235},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2607.16235v4},
}
```

## License

Code: MIT. Dataset: governed by a separate Data Use Agreement (see
[DATASET.md](DATASET.md)). Models: [BigScience OpenRAIL-M](https://www.licenses.ai/s/BigScience-Open-RAIL-M-License.pdf).
