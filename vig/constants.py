"""Project-wide constants. Every module imports from here so names never drift."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'

# Released SEED-VIG channel order (Raw_Data EEG.chn). OZ is present, CPZ is not.
ALL_CHANNELS = ['FT7', 'FT8', 'T7', 'T8', 'TP7', 'TP8', 'CP1', 'CP2', 'P1',
                'PZ', 'P2', 'PO3', 'POZ', 'PO4', 'O1', 'OZ', 'O2']
# Greedy forward selection on all subjects (channel_select, LR macro-F1) -- corrected names.
GREEDY8 = ['TP8', 'PO4', 'T7', 'O2', 'POZ', 'TP7', 'P2', 'OZ']
# Unicorn Hybrid Black factory montage (only PZ and OZ exist in SEED-VIG)
UNICORN_DEFAULT = ['FZ', 'C3', 'CZ', 'C4', 'PZ', 'PO7', 'OZ', 'PO8']

THRESHOLDS = (0.35, 0.70)                 # PERCLOS -> Awake / Tired / Drowsy
CLASS_NAMES = ('Awake', 'Tired', 'Drowsy')
N_WIN = 885                               # 8-s windows per session
N_SESSIONS = 23
CALIB_WINDOWS = 38                        # 38 x 8 s = 5 min 4 s unlabeled calibration
BANDS = {'theta': (4, 8), 'alpha': (8, 14), 'beta': (14, 31), 'gamma': (31, 50)}

SEED = 20261123
KAGGLE_ID = 'mojahidmahin/seed-vig'
