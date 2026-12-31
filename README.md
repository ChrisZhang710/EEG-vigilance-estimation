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

**One file of the driving dataset is a copy.** In both releases `s04_051130m.set` holds the recording `s05_051120m` (same samples and events, and its
header says so). With both files, leave-one-subject-out would train and test on the same recording. The code skips the file (`DUPLICATE` in
`vig/cao_data.py`), which leaves 26 participants and 61 sessions. In 2.5% of the trials the recorded response starts less than 0.2 s after the
lane departure, mostly within 20 ms. They are part of the main label; `jne_checks.py fast_fit fast_trials` repeats the comparison without them.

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

The manuscript itself is built from the saved predictions of these runs. The scripts below read `runs/2026-11-23/`, so use
`--date 2026-11-23` in the commands above. They need a CPU only, unless marked, and write to `runs/2026-12-28/`:

```bash
python scripts/domain_generalization.py --set realtime   # MLP and adversarial networks; also --set offline, eog, driving; --within: within-session loss (realtime, driving)
python scripts/rankfix_and_gru.py --only GRU             # recurrent network, both datasets (GPU)
python scripts/fm_calibrated.py                          # foundation models with per-user scaling (GPU)
python scripts/no_gamma.py --cls                         # logistic regression without the gamma band
python scripts/line_noise_check.py                       # features after a notch filter
python scripts/frozen_probes.py embed fit curve nested   # frozen CBraMod and LaBraM encoders on eight electrodes, both datasets (3 h)
python scripts/tangent_space.py                          # features of the tangent-space model
python scripts/jne_analysis.py models scale trend features level published curves calibration driving sensitivity
python scripts/jne_analysis.py alarm alarm_driving       # alarms with fully nested settings
python scripts/frozen_probes.py embed_checks fit_checks  # encoders on the headset's factory electrodes and above 4 Hz, inner outputs (1.5 h)
python scripts/session_loss_nets.py                      # networks with the within-session loss (both output layers), factory electrodes (GPU, 1-2 days)
python scripts/jne_checks.py trials timing nesting loss session_ridge calibration_spread updating encoders nets   # needs a C compiler; 10 min
python scripts/jne_checks.py nets_stored mlp_stored stored_summary   # inner scores within sessions, strictly nested common scale (resumes; 15 min)
python scripts/jne_checks.py configurations calibration_state power raw_transfer adversarial_within ceiling   # further checks of the supplement (10 min)
python scripts/filtered_label_nets.py --label && python scripts/filtered_label_nets.py   # networks trained without impossible reaction times in the label, and EEG-Conformer in all folds without the duplicated file (GPU, 9 h)
python scripts/jne_checks.py fast_fit fast_trials clean_folds classes   # driving dataset without impossible reaction times in the label; three classes from the ridge output (10 min)
python scripts/driving_conditions.py windows embed fit mlp nets summary   # driving dataset: cleaned / raw recordings x electrodes x loss (needs the raw release; 3 h)
python run_all.py cao && python run_all.py p7 --parts cao && python scripts/jne_checks.py unchanged   # the unchanged SEED-VIG model in the driving dataset
python scripts/figures_jne.py                            # Figs. 2-6 and two figures of the supplement
```

`scripts/jne_core.py` holds the scoring (within sessions, averaged per subject) and the nested ridge. Every paired test of the
paper, with means, difference, 95% interval and unadjusted and Holm-adjusted p, is in `results/all_tests.csv`.

| Result in the paper | Command |
|---|---|
| Fig. 2, trend | `jne_analysis.py trend`, `run_all.py cao`, `jne_checks.py unchanged` |
| Fig. 3, scale and level | `jne_analysis.py scale level` |
| Fig. 4, Table 1, models | `jne_analysis.py models driving`, `driving_conditions.py summary`, `jne_checks.py fast_trials clean_folds` |
| Fig. 5, Table 2, features and controls | `jne_analysis.py features`, `run_all.py interpret` |
| Fig. 6, Table 3, alarms | `jne_analysis.py alarm alarm_driving` |
| Table 4, both datasets | all of the above |
| Within-session loss | `jne_checks.py loss session_ridge encoders nets stored_summary` |
| Timing of the reaction-time label, strictly nested common-scale scores, factory positions | `jne_checks.py trials timing nesting encoders` |
| Random splits, fine-tuning curves, labelled windows, artefacts in the calibration, cost | `run_all.py run`, `fmcurves`, `report`, `p7`, `compute` |

Other scripts are earlier checks, kept because the supplement quotes single numbers from them or for reference:
`level_ablation.py`, `tracking_checks.py`, `index_vs_ridge.py`, `false_alarm_states.py`, `gru_and_limits.py`, `review_checks.py`,
`published_comparison.py`, `error_and_controls.py`, `further_checks.py`, `driving_label_checks.py`, `audit_outputs.py`.
`python tests/test_pipeline.py` runs numerical safety tests (alignment, causality) without data.

Useful options: `--only <substring>` runs a subset, `--device cpu-only` runs only the linear models,
`--date YYYY-MM-DD` chooses the output folder, `--force` re-runs finished experiments.

The EmoCaps baseline reported in the paper used a PyTorch port of EmoCaps-Tf that is **not** included here (see
`THIRD_PARTY.md`); `run_all.py run` skips the EmoCaps experiments when that code is absent. All other results can be
reproduced from this repository. For the paper, the duplicated file was removed at the end: of the networks trained on a GPU in the driving dataset,
only the fold of participant 5 was trained again, and the other 25 folds are from before the removal, so a complete new run gives slightly different values.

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
