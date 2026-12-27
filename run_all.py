"""
Single entry point for the SEED-VIG cross-subject study.

  python run_all.py prepare                 # session map, per-window DE, raw-EEG caches
  python run_all.py run                     # every experiment in configs/experiments.yaml
  python run_all.py run --only EEGNet       # subset (substring match on the run name)
  python run_all.py run --device cpu-only   # only linear models (no GPU)
  python run_all.py report                  # tables, paired tests (Holm), figures
  python run_all.py anchors                 # P1-5 anchor calibration on the real-time outputs
  python run_all.py alarms                  # P1-7 alarm simulation (detection, false alarms/h, delay)
  python run_all.py pairwise                # P1-6: 'more tired than D min ago?' pairwise vs. direct regression
  python run_all.py decheck                 # P2: per-window DE vs. official de_movingAve / de_LDS
  python run_all.py export                  # P3 / P5-2: final pilot models on all 21 subjects -> models/ + checks
  python run_all.py export --verify-only    # P5-2: check models/ against models/MANIFEST.json (SHA-256)
  python run_all.py external                # ds004902 sleep-deprivation validation (data/external/ds004902)
  python run_all.py cao                     # Cao 2019 driving-RT validation (data/external/cao2019)
  python run_all.py interpret               # P4-3: weights, activation patterns, ablation, EMG check
  python run_all.py compute                 # P4-4: parameters, inference time, memory, latency budget
  python run_all.py alarmadapt              # per-user alarm threshold on Cao 2019 (LOSO)
  python run_all.py caoprep                 # P6-2: Cao 2019 caches for the full protocol (data/cao_cache)
  python run_all.py caobench                # P6-2: the full protocol inside Cao 2019 (models x electrode sets)
  python run_all.py dstopo                  # P6-3: ds004902 61-electrode topography of sleep deprivation
  python run_all.py fmcurves                # P7-2: learning curves of CBraMod / LaBraM fine-tuning
  python run_all.py p7                      # P7-3 / P7-4 / P7-6 / P7-7 analyses (CPU)
  python run_all.py pilot                   # P5-4: pilot analysis (pre-registered plan); --simulate 6 = software test
  python run_all.py lcurve --parts fast|deep|analyse   # P9-F learning curve (training subjects)
  python run_all.py paper                   # LaTeX assets (figures, tables, numbers) + compile PDFs
  python run_all.py all                     # prepare + run + report + anchors + alarms + paper

Outputs go to runs/<date>/ (default: today), e.g. runs/2026-11-23/realtime__Ridge-8/.
Re-running skips experiments whose predictions.npz already exists (use --force to redo).
"""
import argparse
import datetime as dt
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from vig.experiment import Exp  # noqa: E402

OPT_IN_BLOCKS = {'p9_deformer'}          # P9-N: EEG-Deformer stopped, kept for a possible reviewer request
GPU_MODELS = {'emocaps', 'eegnet', 'shallow', 'conformer', 'cbramod', 'labram', 'vignet', 'icnn', 'deformer', 'gru'}


def load_experiments(path=ROOT / 'configs' / 'experiments.yaml'):
    cfg = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    exps = []
    for block, spec in cfg.items():
        for e in spec['experiments']:
            modes = [e.pop('mode')] if 'mode' in e else spec.get('modes', ['realtime'])
            for m in modes:
                d = dict(e)
                base = d.pop('name')
                exps.append((block, Exp(name=f'{m}__{base}', mode=m, **d)))
    return exps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('step', choices=['prepare', 'run', 'report', 'anchors', 'alarms', 'pairwise', 'decheck', 'export', 'external', 'cao', 'interpret', 'compute', 'alarmadapt', 'pilot', 'caoprep', 'caobench', 'dstopo', 'fmcurves', 'p7', 'p8features', 'p8', 'p9', 'lcurve', 'caoraw', 'paper', 'all'])
    ap.add_argument('--no-compile', action='store_true', help='paper: write assets only')
    ap.add_argument('--date', default=dt.date.today().isoformat())
    ap.add_argument('--only', default=None, help='comma list of substrings of run names')
    ap.add_argument('--block', default=None, help='main | leakage | legacy')
    ap.add_argument('--device', default='all', choices=['all', 'gpu-only', 'cpu-only'])
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--draws', type=int, default=None, help='lcurve: draws per n (default: 3 fast, 1 deep)')
    ap.add_argument('--parts', default=None, help='p7: comma list of nested,robust,timing,overlap,cao,caoraw')
    ap.add_argument('--models', default=None, help='export: comma list of pilot model names (default: all)')
    ap.add_argument('--verify-only', action='store_true', help='export: only check the SHA-256 manifest')
    ap.add_argument('--pilot-dir', default=None, help='pilot: folder with one sub-folder per session (default data/pilot)')
    ap.add_argument('--simulate', type=int, default=0, help='pilot: write N simulated sessions and analyse them')
    ap.add_argument('--data-root', default=None, help='SEED-VIG dir (default: kagglehub)')
    a = ap.parse_args()
    out = ROOT / 'runs' / a.date

    if a.step in ('prepare', 'all'):
        from vig.prepare import prepare
        prepare(a.data_root)

    if a.step in ('run', 'all'):
        from vig.channels import nested_channels
        from vig.experiment import run
        exps = load_experiments()
        if a.block:
            exps = [x for x in exps if x[0] == a.block]
        else:                                    # opt-in blocks (not in the paper): run only with --block
            exps = [x for x in exps if x[0] not in OPT_IN_BLOCKS]
        if a.only:
            keys = a.only.split(',')
            exps = [x for x in exps if any(k in x[1].name for k in keys)]
        if a.device == 'gpu-only':
            exps = [x for x in exps if x[1].model in GPU_MODELS]
        elif a.device == 'cpu-only':
            exps = [x for x in exps if x[1].model not in GPU_MODELS]
        try:                                # EmoCaps port is not distributed (THIRD_PARTY.md)
            import eeg_network  # noqa: F401
        except ImportError:
            skipped = [e.name for _, e in exps if e.model == 'emocaps']
            if skipped:
                print(f'EmoCaps code not found: skipping {len(skipped)} EmoCaps experiment(s)', flush=True)
            exps = [x for x in exps if x[1].model != 'emocaps']
        nested = None
        if any(e.channels == 'nested8' for _, e in exps):
            nested = nested_channels(out / 'nested_channels.json')
        out.mkdir(parents=True, exist_ok=True)
        logf = open(out / 'run.log', 'a', encoding='utf-8')

        def log(msg):
            print(msg, flush=True)
            logf.write(msg + '\n'); logf.flush()
        for block, e in exps:
            if (out / e.name / 'predictions.npz').exists() and not a.force:
                log(f'skip {e.name} (exists)')
                continue
            log(f'=== {block}: {e.name}')
            run(e, out, nested=nested, log=log)

    if a.step in ('report', 'all'):
        from vig.report import report
        report(out, load_experiments())

    if a.step in ('anchors', 'all'):
        from vig.anchors import anchor_report
        from vig.report import collect
        R = collect(out, load_experiments(), verbose=False)
        anchor_report(R['runs'], R['meta'], out)
        from vig.anchors_extra import anchor_variant_report
        anchor_variant_report(R['runs'], R['meta'], out)
        from vig.drift import drift_report
        drift_report(R['runs'], R['meta'], out)

    if a.step in ('alarms', 'all'):
        from vig.alarms import alarm_report
        from vig.report import collect
        R = collect(out, load_experiments(), verbose=False)
        alarm_report(R['runs'], R['info'], R['meta'], out)
        from vig.alarms_extra import alarm_extra_report
        alarm_extra_report(R['runs'], R['info'], R['meta'], out)

    if a.step in ('pairwise', 'all'):
        from vig.pairwise import pairwise_report
        from vig.report import collect
        R = collect(out, load_experiments(), verbose=False)
        pairwise_report(R['runs'], R['meta'], out)

    if a.step == 'decheck':
        from vig.de_check import de_check
        out.mkdir(parents=True, exist_ok=True)
        de_check(out, a.data_root)

    if a.step == 'export':
        import json as _json
        from vig.export import export_all, verify_manifest
        if a.verify_only:
            print(_json.dumps(verify_manifest(), indent=1))
        else:
            out.mkdir(parents=True, exist_ok=True)
            chk, _ = export_all(out, a.models.split(',') if a.models else None)
            print(_json.dumps({k: v for k, v in chk.items() if k != 'feedback_alarm_replay'}, indent=1, default=float))
            print(_json.dumps(chk['feedback_alarm_replay']['summary'], indent=1))

    if a.step == 'caoprep':
        from vig.cao_data import prepare as cao_prepare
        cao_prepare()

    if a.step == 'caobench':
        from vig.cao_bench import run_all_exps
        run_all_exps(out, a.only.split(',') if a.only else None, a.block)
        from vig.cao_report import cao_bench_report
        cao_bench_report(out)

    if a.step == 'dstopo':
        from vig.ds_topo import run as ds_topo_run
        ds_topo_run(out)

    if a.step == 'fmcurves':
        from vig.fm_curves import run as fm_run
        fm_run(out)

    if a.step == 'caoraw':                          # P7-5: raw Cao release, causal pre-processing (set before vig.cao_*)
        import os
        os.environ['VIG_CAO_CACHE'] = str(ROOT / 'data' / 'cao_cache_raw')
        os.environ['VIG_CAO_SUB'] = 'cao_raw'
        from vig.cao_raw import run as cao_raw_run
        cao_raw_run(out)

    if a.step == 'p7':
        from vig.p7 import p7_all
        p7_all(out, *( [a.parts.split(',')] if a.parts else []))

    if a.step == 'p8features':                      # P8 inputs: data/X_p8_*.npy
        from vig.p8 import make_features
        make_features()

    if a.step == 'p8':                              # P8 analyses on the finished runs
        from vig.p8 import p8_all
        p8_all(out, *( [a.parts.split(',')] if a.parts else []))

    if a.step == 'p9':                              # P9 analyses for the second mock review (2026-12-01)
        from vig.p9 import p9_all
        p9_all(out)

    if a.step == 'lcurve':                          # P9-F learning curve over the number of training subjects
        from vig.lcurve import analyse, run_lcurve
        part = a.parts or 'fast'
        if part == 'analyse':
            analyse(out)
        else:
            run_lcurve(out, part, a.draws, log=lambda s: print(s, flush=True))

    if a.step == 'pilot':
        from vig.pilot import SIM_DIR, analyse, simulate_sessions
        if a.simulate:
            dirs = simulate_sessions(n=a.simulate)
            G = analyse(dirs, out / 'pilot_sim', simulated=True)
        else:
            root = Path(a.pilot_dir) if a.pilot_dir else ROOT / 'data' / 'pilot'
            dirs = sorted(d for d in root.iterdir() if (d / 'session.json').exists()) if root.exists() else []
            if not dirs:
                raise SystemExit(f'no session folders in {root}')
            G = analyse(dirs, out / 'pilot')
        print(G)

    if a.step == 'external':
        from vig.external_ds004902 import external_report
        external_report(out)

    if a.step == 'cao':
        from vig.external_cao2019 import cao_report
        cao_report(out)

    if a.step == 'interpret':
        from vig.interpret import interpret_report
        interpret_report(out, a.data_root)

    if a.step == 'alarmadapt':
        from vig.alarm_adapt import alarm_adapt_report
        alarm_adapt_report(out)

    if a.step == 'compute':
        from vig.compute import compute_report
        compute_report(out)

    if a.step in ('paper', 'all'):
        from vig.paper import paper
        paper(out, load_experiments(), compile_pdf=not a.no_compile)


if __name__ == '__main__':
    main()
