# Third-party code, models and data

## Code copied or ported into this repository

| Component | Where | Origin | Licence | Notes |
|---|---|---|---|---|
| CBraMod backbone | `vig/cbramod.py` | trimmed copy of `models/cbramod.py` and `models/criss_cross_transformer.py`, [wjq-learning/CBraMod](https://github.com/wjq-learning/CBraMod) | MIT, (c) 2025 Jiquan Wang, [`licenses/CBraMod_MIT.txt`](licenses/CBraMod_MIT.txt) | parameter names unchanged |
| LaBraM encoder | `vig/labram.py` | trimmed copy of `modeling_finetune.py`, [935963004/LaBraM](https://github.com/935963004/LaBraM) (itself based on BEiT-v2 / timm) | MIT, (c) 2024 Weibang Jiang, [`licenses/LaBraM_MIT.txt`](licenses/LaBraM_MIT.txt) | parameter names unchanged |
| EmoCaps-PT (**not included**) | only the wrapper `vig/models.py` (`emocaps_fit_predict`); the port itself is not distributed | PyTorch port of [EmoCaps-Tf](https://github.com/Aadimator/EmoCaps-Tf) (archived; its README says the uploaded code may not be the version used for the paper) and [Efficient-CapsNet](https://www.nature.com/articles/s41598-021-93977-0) (Mazzia et al., 2021) | not verified | the port is not distributed because its licence could not be verified; the EmoCaps experiments are skipped |
| EEGNet-8,2 | `vig/models.py` (`EEGNet`) | own implementation of Lawhern et al., *J. Neural Eng.* 15:056013 (2018) | own code | no code copied |
| EEG-Deformer | `vig/fatigue_nets.py` (`Deformer` and its `_`-prefixed helper classes) | adapted from `models/EEGDeformer.py`, [yi-ding-cs/EEG-Deformer](https://github.com/yi-ding-cs/EEG-Deformer) (Ding et al., *IEEE JBHI* 2024) | **CBCR License 1.0, non-commercial use only**, (c) 2022 Centre for Brain Computing Research, [`licenses/EEG-Deformer_CBCR.txt`](licenses/EEG-Deformer_CBCR.txt) | einops replaced by reshape; input 8 x 1024 and 1 / 3 outputs. **Not used in the paper** (stopped; only the opt-in experiment block `p9_deformer`, run with `--block p9_deformer`). This class is the only non-commercial component |
| InterpretableCNN | `vig/fatigue_nets.py` (`InterpretableCNN`) | follows `InterpretableCNN.py`, [cuijiancorbin/EEG-based-Cross-Subject-Driver-Drowsiness-Recognition-with-an-Interpretable-CNN](https://github.com/cuijiancorbin/EEG-based-Cross-Subject-Driver-Drowsiness-Recognition-with-an-Interpretable-CNN) (Cui et al., *IEEE TNNLS* 2023) | CC0 1.0 | batch norm with running statistics (see docstring) |
| VIGNet | `vig/fatigue_nets.py` (`VIGNet`) | own PyTorch implementation of Ko et al., IEEE BCI 2020 ([wko1014/VIGNet](https://github.com/wko1014/VIGNet), TensorFlow, no licence file) | own code | no code copied (the original has no licence) |

## Models and weights

| Item | Where | Licence | In the repository? |
|---|---|---|---|
| CBraMod pre-trained weights (`pretrained_weights.pth`, 19.8 MB) | `models/pretrained/cbramod/` | MIT (as the code) | **no**: `python scripts/download_pretrained.py cbramod` (SHA-256 checked) |
| LaBraM-Base pre-trained weights (`labram-base.pth`, 96.6 MB) | `models/pretrained/labram/` | MIT (as the code) | **no**: `python scripts/download_pretrained.py labram` (SHA-256 checked) |
| Exported models (`models/*.json`, `models/pilot_*.pt`) | `models/` | trained on SEED-VIG | **no**: `python run_all.py export` |

## Python packages (installed, not redistributed)

Licences as declared in the installed package metadata (`importlib.metadata`), versions from `requirements.txt`.

| Package | Version | Licence |
|---|---|---|
| numpy | 1.26.4 | BSD |
| scipy | 1.17.1 | BSD |
| scikit-learn | 1.9.1 | BSD-3-Clause |
| pandas | 3.0.6 | BSD-3-Clause |
| matplotlib | 3.11.2 | Matplotlib licence (PSF-based) |
| PyYAML | 6.0.3 | MIT |
| torch | 2.11.0 | BSD-3-Clause |
| braindecode (ShallowConvNet, EEG-Conformer) | 2.1.0 | BSD-3-Clause |
| mne | 1.12.1 | BSD-3-Clause |
| einops | 0.8.2 | MIT |
| h5py | 3.12.1 | BSD-3-Clause |
| kagglehub | 1.0.3 | Apache-2.0 |
| joblib | 1.6.0 | BSD-3-Clause |
| psutil | 7.2.2 | BSD-3-Clause |
| tqdm | 4.70.1 | MPL-2.0 AND MIT |
| openpyxl | 3.1.5 | MIT |
| pilot only: pylsl | 1.16.2 | MIT |
| pilot only: opencv-python, opencv-contrib-python | 4.10.0.84 | Apache-2.0 |
| pilot only: mediapipe (Face Mesh) | 0.10.14 | Apache-2.0 |
| pilot only: jax, jaxlib (mediapipe dependency) | 0.4.30 | Apache-2.0 |

## Data (never redistributed here)

| Data | Licence / terms | Notes |
|---|---|---|
| SEED-VIG (Zheng & Lu, *J. Neural Eng.* 14:026017, 2017) | BCMI licence agreement | obtained by the user; `data/` is git-ignored except `data/session_map.csv` (file names and subject numbers only) |
| OpenNeuro ds004902 (Xiang et al., *Sci. Data* 11:427, 2024) | CC0 | `data/external/`, git-ignored |
| Cao et al. 2019 (*Sci. Data* 6:19), figshare 7666055 | CC BY 4.0 | `data/external/`, git-ignored |
