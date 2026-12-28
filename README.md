# EEG vigilance estimation

Code for the paper

> J.-M. Zhang *et al.*, **What transfers to a new user? A causal cross-subject evaluation of EEG vigilance estimation
> with eight electrodes.** Manuscript in preparation (2026).

The study estimates vigilance (PERCLOS) from **8 EEG electrodes** for a **new user**, under a causal (real-time)
pipeline: per-window features, causal filtering, a 5-minute **unlabeled** calibration at the start, and a causal EMA.
All models are evaluated with nested leave-one-subject-out (LOSO) validation on SEED-VIG, and the deployed model is
tested unchanged on an independent simulated-driving dataset (Cao et al., 2019).

## Repository layout

| Path | Content |
|---|---|
| `run_all.py` | single entry point (see below) |
| `configs/experiments.yaml` | every experiment (model, channels, task, split, offline / real-time) |
| `vig/` | data preparation, features, models, evaluation, statistics, alarms, external validation, figures and tables |
| `scripts/` | download helpers, post hoc checks and the real-time demo for the g.tec Unicorn Hybrid Black |
| `data/session_map.csv` | SEED-VIG file name to subject mapping (no EEG data) |
| `licenses/` | licences of third-party code included here (CBraMod, LaBraM; both MIT) |
| `THIRD_PARTY.md` | third-party code, weights, packages and data |

## Installation

Tested on Windows 11 and Python 3.12 with an NVIDIA RTX 5070 Ti (CUDA 12.8).

```bash
python -m venv .venv
# install PyTorch first (CUDA 12.8 build; use the plain `pip install torch==2.11.0` for CPU only)
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
# optional: real-time demo with the Unicorn headset
pip install -r requirements-pilot.txt
```

## Data

No EEG data are redistributed here.

| Dataset | Source | Where the code expects it |
|---|---|---|
| SEED-VIG (Zheng & Lu, 2017) | BCMI laboratory, SJTU (licence agreement). `python run_all.py prepare` can also fetch it through `kagglehub` | `--data-root` or the kagglehub cache |
| Cao et al. (2019), multi-channel EEG recordings during a sustained-attention driving task | figshare [10.6084/m9.figshare.7666055](https://doi.org/10.6084/m9.figshare.7666055) (CC BY 4.0) | `data/external/cao2019/` |
| Cao et al. (2019), raw release (optional) | figshare 6427334, `python scripts/download_cao_raw.py` | `data/external/cao2019_raw/` |

Pre-trained foundation-model weights (CBraMod, LaBraM) are downloaded and checked by SHA-256 with
`python scripts/download_pretrained.py cbramod` and `python scripts/download_pretrained.py labram`.

## Reproducing the paper

```bash
python run_all.py prepare        # session map, per-window differential entropy, raw-EEG caches
python run_all.py run            # every experiment in configs/experiments.yaml  (runs/<date>/)
python run_all.py report         # tables, paired Wilcoxon tests with Holm correction, figures
python run_all.py alarms         # label-free alarm simulation
python run_all.py cao            # external validation on Cao et al. (2019)
python run_all.py caoprep        # Cao et al. (2019) caches for the full protocol
python run_all.py caobench       # replication of the full protocol inside Cao et al. (2019)
python run_all.py interpret      # weights, activation patterns, ablations
python run_all.py compute        # parameters, inference time, memory, latency budget
python run_all.py fmcurves       # CBraMod / LaBraM fine-tuning curves
python run_all.py p7             # normalisation ablation, robustness, timing analyses
python run_all.py p8features && python run_all.py p8    # fixed spectral index and alarm analyses
python run_all.py p9             # alarm latency, unsmoothed correlations, network settings
python run_all.py lcurve --parts fast    # number of training subjects; then --parts deep and --parts analyse
python run_all.py caoraw         # sensitivity analysis on the raw release of Cao et al. (2019)
python run_all.py paper --no-compile                    # numbers, tables and figures -> report/generated, report/figures
```

The checks marked as post hoc in the paper are separate scripts. They read the runs of `runs/2026-11-23/`, so use
`--date 2026-11-23` in the commands above, and write to `runs/2026-12-22/`:

```bash
python scripts/level_ablation.py       # normalisation ablation with lambda chosen by CCC or RMSE
python scripts/tracking_checks.py      # autocorrelation, time scale, lag and calibration length (after level_ablation.py)
python scripts/line_noise_check.py     # effect of a 50-Hz notch filter on the features (needs the cache written by prepare)
python scripts/index_vs_ridge.py       # fixed spectral index against the ridge model, both datasets
python scripts/false_alarm_states.py   # PERCLOS at the time of each false alarm
python scripts/rankfix_and_gru.py --only GRU   # recurrent baseline, both datasets (GPU)
python scripts/gru_and_limits.py       # GRU against the ridge; corrected outputs limited to 0-1
python scripts/review_checks.py        # delta and gamma band, lagged ridge, episodes, re-triggers, label alignment, threshold unit, electrode selection
python scripts/domain_generalization.py --set realtime   # adversarial domain generalization networks (CPU; also --set offline, eog, driving; then --analyse)
python scripts/published_comparison.py # scores per session for the comparison with published results; level correlation of every model
python scripts/no_gamma.py --cls          # ridge without the gamma band: logistic regression (cached), then
python scripts/no_gamma.py                # tracking, eye and time controls, classes and the relative alarm
python scripts/error_and_controls.py scale nets post tost rt bands sites eyes alarm   # split of the squared error, least-squares rescaling, further post hoc checks (CPU)
python scripts/figures_jne.py             # figures of the alarm (needs the outputs of `run_all.py paper` and of the line above)
python scripts/fm_calibrated.py        # foundation models with per-user calibration and spatial electrode order (GPU)
python scripts/driving_label_checks.py # reaction-time label: range, limits, scale correction per person
python scripts/audit_outputs.py        # sanity check of every saved run
python tests/test_pipeline.py          # numerical safety tests (alignment, causality); no data needed
```

Useful options: `--only <substring>` runs a subset, `--device cpu-only` runs only the linear models,
`--date YYYY-MM-DD` chooses the output folder, `--force` re-runs finished experiments.

The EmoCaps baseline reported in the paper used a PyTorch port of EmoCaps-Tf that is **not** included here (see
`THIRD_PARTY.md`); `run_all.py run` skips the EmoCaps experiments when that code is absent. All other results can be
reproduced from this repository.

## Real-time demo (g.tec Unicorn Hybrid Black)

```bash
python run_all.py export                                   # train the final models on all 21 SEED-VIG subjects -> models/
python scripts/unicorn_realtime.py --source file --file <SEED-VIG raw .mat> --speed 1   # replay test
python scripts/unicorn_realtime.py --source lsl            # live, Unicorn streamed through LSL
```

The demo is a research prototype, not a medical device.

## Licence

The code in this repository is released under the [MIT License](LICENSE). Third-party code keeps its own licence
(`vig/cbramod.py` and `vig/labram.py`: MIT, see `licenses/`). The datasets are not covered by this licence; obtain them
from their providers under their own terms.

## Citation

Please cite the paper above once published. Citation metadata for the code is in `CITATION.cff`.
