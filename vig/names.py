"""
P9 (2026-12-01, second mock review, minor comment 1): readable model names in the generated tables.

relabel_tables(gen) rewrites the display text of report/generated/tab_*.tex after every table has been written
(vig.paper.paper calls it last). Only table text changes: macro names (\\res{...}, \\pe{...}, \\cao{...}, ...) live in
the other generated files and are not touched, and run names in runs/ are unchanged.

  EEGNet-8-reg / -cls          -> EEGNet-8; in a table that lists both the classifier and the regressor of the same
                                  network (tab_main_*, tab_settings, tab_tests*): EEGNet-8 (classifier) / (regressor)
  Conformer / Shallow          -> EEG-Conformer / ShallowConvNet;  CBraModLP-8 -> CBraMod-8 probe
  run-name suffixes            -> words in parentheses (ctx3: 24-s input, noEA, incEA, EAtr-incEAte, E40, s2 / s3,
                                  recipe, partial, full, full-lr1e5)
  X-random10fold / X-LOSubO    -> X, random 10-fold / X, leave-one-subject-out
  Cao montages                 -> ours8: our 8, cao8: re-selected 8, all30: all 30 (e.g. Ridge-ours8 -> Ridge (our 8))
"""
import re
from pathlib import Path

ARCH = {'Conformer': 'EEG-Conformer', 'Shallow': 'ShallowConvNet', 'CBraModLP': 'CBraMod', 'Probe': 'CBraMod probe',
        'ICNN': 'InterpretableCNN', 'Deformer': 'EEG-Deformer'}          # P9-M
SUFFIX = {  # longest first
    'EAtr-incEAte': 'EA in training, incremental EA at test',
    'incEA-E40': 'incremental EA, $\\leq$40 epochs',
    'full-lr1e5': 'all windows, backbone lr $10^{-5}$',
    'noEA': 'z-score, no EA',
    'incEA': 'incremental EA',
    'E40': '$\\leq$40 epochs',
    'ctx3': '24-s input',
    'recipe': "authors' recipe",
    'partial': 'last 2 layers tuned',
    'full': 'all windows, $\\leq$10 epochs',
    's2': 'seed 2',
    's3': 'seed 3',
    'random10fold': 'random 10-fold',
    'LOSubO': 'leave-one-subject-out',
}
MONT = {'ours8': 'our 8', 'cao8': 're-selected 8', 'all30': 'all 30', 'frontal-noFp': 'frontal without Fp',
        'frontal': 'frontal', 'unicorn-default': 'Unicorn default'}
_SUF = '|'.join(re.escape(k) for k in sorted(SUFFIX, key=len, reverse=True))
_RUN = re.compile(r'(?<![\w@{-])(EEGNet|ShallowConvNet|Shallow|EEG-Conformer|Conformer|EmoCaps|CBraModLP|CBraMod|LaBraM|LR|Ridge|Probe|VIGNet|ICNN|Deformer)-'
                  r'(8|17|nested8|ours8|cao8|all30|frontal-noFp|frontal|unicorn-default)'
                  r'(?:-(reg|cls))?((?:-(?:' + _SUF + r'))*)(?![\w-])')


def readable(text, task_words=False):
    def sub(m):
        arch, n, task, suf = m.group(1), m.group(2), m.group(3), m.group(4)
        if n in MONT:                                            # Cao 2019 montages: "EEGNet (our 8)"
            name, extra = ARCH.get(arch, arch), [MONT[n]]
        else:
            name = ARCH.get(arch, arch) + f'-{n}' + (' probe' if arch == 'CBraModLP' else '')
            extra = []
        words = [SUFFIX[s] for s in re.findall(_SUF, suf)] if suf else []
        if words and words[-1] in ('random 10-fold', 'leave-one-subject-out') and not extra:
            return name + ', ' + ', '.join(words)
        if task_words and task:
            extra = ['regressor' if task == 'reg' else 'classifier'] + extra
        extra += words
        return name + (f' ({"; ".join(extra)})' if extra else '')
    text = _RUN.sub(sub, text)
    # montage labels standing alone (tab_cao_*: "Ridge / LR (ours8)", "ours8 (Unicorn positions)")
    text = re.sub(r'\(ours8\)', '(our 8)', text)
    text = re.sub(r'\(all30\)', '(all 30)', text)
    text = re.sub(r'(?<![\w@{-])ours8 \(', 'our 8 (', text)
    text = re.sub(r'(?<![\w@{-])cao8 \(', 're-selected 8 (', text)
    # "EEGNet-8 (classifier) (offline)" -> "EEGNet-8 (classifier; offline)"; let ShallowConvNet break in narrow cells
    text = re.sub(r'\(([^()&]*)\) \((offline|real-time|real time)\)', r'(\1; \2)', text)
    text = re.sub(r'(?<![\\\w])ShallowConvNet-', r'Shallow\\-ConvNet-', text)
    return text


def _both_tasks(text):
    """True if some run appears both as -cls and as -reg in the file (then the task must stay visible)."""
    seen = {}
    for m in _RUN.finditer(text):
        if m.group(3):
            seen.setdefault((m.group(1), m.group(2)), set()).add(m.group(3))
    return any(len(v) == 2 for v in seen.values())


def relabel_tables(gen):
    changed = []
    for f in sorted(Path(gen).glob('tab_*.tex')):
        t = f.read_text(encoding='utf-8')
        new = readable(t, task_words=_both_tasks(t))
        if new != t:
            f.write_text(new, encoding='utf-8')
            changed.append(f.name)
    return changed
