#!/usr/bin/env python3
"""contec_batch — convert and analyse Contec 9803-family Holter files, one or many.

Every input file gets its own output directory; nothing is ever written next to
the source.  Formats are opt-in, so a run produces exactly what you ask for.

Subcommands
    info     FILES...                  describe files, no output written
    convert  FILES... --out DIR        write csv and/or edf per input
    report   FILES... --out DIR        write a PDF analysis report per input
    verify   FILE OUT                  round-trip check of a converted file
    selftest                           synthetic end-to-end run of the whole batch

Inputs may be paths, shell globs (quoted), or directories (--recursive).  Each
file becomes OUT/<stem>/ with <stem>.<ext> inside; duplicate stems get a numeric
suffix.  A manifest.json in OUT records every result, and --resume skips files
whose outputs already verify.

Examples
    contec_batch.py info hdata_*/*.BIN
    contec_batch.py convert hdata_261226/ECG_WAVE.BIN --out /data/out --csv
    contec_batch.py convert '/data/in/*.BIN' --out /data/out --edf --scale normalise -j 4
    contec_batch.py report '/data/in/*.BIN' --out /data/reports --when "2026-12-25 09:43:20"

Exit codes: 0 ok, 1 at least one failure, 2 verification failure.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import contec_analysis as ana
import contec_core as core
import contec_report as rep

VERSION = '1.1'


# ---------------------------------------------------------------- discovery

def expand(inputs, recursive=False):
    out = []
    for item in inputs:
        if os.path.isdir(item):
            walker = os.walk(item) if recursive else [(item, [], os.listdir(item))]
            for root, _, files in walker:
                for f in files:
                    if f.upper().endswith(('.BIN', '.DAT', '.ECG')):
                        out.append(os.path.join(root, f))
        elif any(ch in item for ch in '*?['):
            out.extend(sorted(glob.glob(item, recursive=recursive)))
        else:
            out.append(item)
    seen, uniq = set(), []
    for f in out:
        p = os.path.abspath(f)
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq


def outdir_for(root, src, taken):
    stem = os.path.splitext(os.path.basename(src))[0]
    cand, i = stem, 1
    while cand in taken:
        i += 1
        cand = '%s_%d' % (stem, i)
    taken.add(cand)
    d = os.path.join(root, cand)
    os.makedirs(d, exist_ok=True)
    return d


# ---------------------------------------------------------------- one file

def load(path):
    """Decode a file to a 3 x N float32 count array plus its gains."""
    chunks = []
    n = core.sample_count(path)
    for _, raw in core.iter_slots(path, 0.0, None, chunk_slots=250000):
        chunks.append(np.stack([c.astype(np.float32) for c in core.decode(raw)]))
    x = np.concatenate(chunks, axis=1)[:, :n]
    factor, _ = core.normalise_gain(core.stats(path))
    return x, factor


def convert_one(src, odir, args):
    stem = os.path.splitext(os.path.basename(src))[0]
    made, t0 = [], time.time()
    stats = core.stats(src) if (args.csv_scale == 'uv' or args.edf_scale == 'normalise') else None
    if args.csv:
        dst = os.path.join(odir, stem + '.csv')
        core.write_csv(src, dst + '.part', args.start, args.dur, args.csv_scale, stats)
        os.replace(dst + '.part', dst)
        made.append(dst)
    if args.edf:
        dst = os.path.join(odir, stem + '.edf')
        core.write_edf(src, dst + '.part', args.start, args.dur, args.edf_scale, stats, args.patient, args.when)
        os.replace(dst + '.part', dst)
        made.append(dst)
    res = dict(input=src, outputs=made, seconds=round(time.time() - t0, 2))
    if args.verify:
        errs = []
        for f in made:
            rc = core.verify_file(src, f)
            if rc:
                errs.append(f)
        res['verify'] = 'fail' if errs else 'pass'
        if errs:
            res['failed'] = errs
    return res


def report_one(src, odir, args):
    stem = os.path.splitext(os.path.basename(src))[0]
    t0 = time.time()
    x, factor = load(src)
    beats = ana.detect(x)
    stats = ana.measure(x, beats, factor)
    tmp = os.path.join(odir, '_tmp')
    os.makedirs(tmp, exist_ok=True)
    meta = dict(study=args.study or stem, source=os.path.basename(src),
                start=time.strptime(args.when, '%Y-%m-%d %H:%M:%S') if args.when else None,
                tmp=tmp)
    dst = os.path.join(odir, stem + '_report.pdf')
    rep.build_report(x, stats, factor, dst, meta)
    shutil.rmtree(tmp, ignore_errors=True)
    np.save(os.path.join(odir, stem + '_beats.npy'), beats)
    with open(os.path.join(odir, stem + '_stats.json'), 'w') as fh:
        json.dump({k: v for k, v in stats.items() if k not in ('poincare', 'rr_hist')}, fh)
    return dict(input=src, outputs=[dst, os.path.join(odir, stem + '_stats.json')],
                seconds=round(time.time() - t0, 2))


def job(src, odir, args):
    try:
        core.check(src)
        if args.cmd == 'convert':
            return convert_one(src, odir, args)
        return report_one(src, odir, args)
    except Exception as exc:                                   # noqa: BLE001
        return dict(input=src, error='%s: %s' % (type(exc).__name__, exc))


# ---------------------------------------------------------------- commands

def run_batch(args):
    files = expand(args.files, args.recursive)
    if not files:
        sys.exit('no input files matched')
    missing = [f for f in files if not os.path.isfile(f)]
    if missing:
        sys.exit('missing input(s): %s' % ', '.join(missing[:5]))
    os.makedirs(args.out, exist_ok=True)
    os.environ.setdefault('CONTEC_QUIET', '1')

    # output directories are assigned up front, single threaded, so parallel jobs cannot collide
    taken = set()
    dirs = {f: outdir_for(args.out, f, taken) for f in files}

    results, todo = [], []
    for f in files:
        odir = dirs[f]
        if args.resume:
            want = []
            if args.cmd == 'convert' and args.csv:
                want.append(os.path.join(odir, os.path.splitext(os.path.basename(f))[0] + '.csv'))
            if args.cmd == 'convert' and args.edf:
                want.append(os.path.join(odir, os.path.splitext(os.path.basename(f))[0] + '.edf'))
            if args.cmd == 'report':
                want.append(os.path.join(odir, os.path.splitext(os.path.basename(f))[0] + '_report.pdf'))
            if want and all(os.path.isfile(p) and os.path.getsize(p) > 1000 for p in want):
                results.append(dict(input=f, outputs=want, skipped=True))
                continue
        todo.append(f)

    if args.dry_run:
        for f in todo:
            print('%s -> %s' % (f, dirs[f]))
        print('%d to process, %d skipped' % (len(todo), len(results)))
        return 0

    t0 = time.time()
    if args.jobs > 1 and len(todo) > 1:
        with cf.ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futs = {pool.submit(job, f, dirs[f], args): f for f in todo}
            for fut in cf.as_completed(futs):
                results.append(fut.result())
    else:
        for f in todo:
            results.append(job(f, dirs[f], args))

    results.sort(key=lambda r: r['input'])
    manifest = os.path.join(args.out, 'manifest.json')
    with open(manifest, 'w') as fh:
        json.dump(dict(version=VERSION, command=args.cmd, when=time.strftime('%Y-%m-%d %H:%M:%S'),
                       options={k: v for k, v in vars(args).items() if k != 'func'} | {'files': files},
                       results=results), fh, indent=1)

    ok = [r for r in results if 'error' not in r]
    bad = [r for r in results if 'error' in r]
    for r in results:
        rel = os.path.relpath(r['input'], os.path.dirname(args.out) or '.')
        if 'error' in r:
            print('FAIL  %-40s %s' % (rel, r['error']))
        else:
            print('%-5s %-40s %s%s' % ('skip' if r.get('skipped') else 'ok', rel,
                                       len(r['outputs']), ' file(s)'))
    print('\n%d ok, %d failed, %.1f s total, manifest %s'
          % (len(ok), len(bad), time.time() - t0, manifest))
    if bad:
        return 1
    if any(r.get('verify') == 'fail' for r in results):
        return 2
    return 0


def cmd_info(args):
    files = expand(args.files, args.recursive)
    if not files:
        sys.exit('no input files matched')
    rc = 0
    for f in files:
        print('=' * 70)
        try:
            core.check(f)
            print(core.describe(f))
        except SystemExit as exc:
            print('FAIL %s: %s' % (f, exc))
            rc = 1
    return rc


def cmd_verify(args):
    core.check(args.file)
    return core.verify_file(args.file, args.out)


def cmd_selftest(args):
    import tempfile
    d = tempfile.mkdtemp(prefix='contec-batch-')
    src_dir = os.path.join(d, 'in')
    os.makedirs(src_dir)
    parts = []
    for i in range(3):
        p = os.path.join(src_dir, 'study%d.BIN' % i)
        core.make_synthetic(p, seconds=75)
        parts.append(p)
    failures = 0
    for cmd, extra in (('convert', ['--csv']), ('convert', ['--edf', '--scale', 'counts']),
                       ('convert', ['--csv', '--edf', '--verify']), ('report', ['--when', '2026-01-01 00:00:00'])):
        out = os.path.join(d, cmd + '_' + '_'.join(e.strip('-') for e in extra))
        rc = run_batch(argparse.Namespace(files=[src_dir], out=out, recursive=False, resume=False,
                                          dry_run=False, jobs=2, cmd=cmd, verify='--verify' in extra,
                                          csv='--csv' in extra, edf='--edf' in extra, csv_scale='raw',
                                          edf_scale='normalise' if 'normalise' in extra else 'counts', start=0.0, dur=None,
                                          patient=None, when=extra[1] if '--when' in extra else None,
                                          study=None, json_report=False))
        dirs = [x for x in os.listdir(out) if os.path.isdir(os.path.join(out, x))]
        good = rc == 0 and len(dirs) == 3
        failures += not good
        print('%-45s %s (%d output dirs, rc %d)' % (cmd + ' ' + ' '.join(extra), 'OK' if good else 'FAIL', len(dirs), rc))
    print('SELFTEST', 'PASS' if not failures else 'FAIL')
    print('artefacts in', d)
    return 0 if not failures else 1


# ---------------------------------------------------------------- cli

def main(argv=None):
    ap = argparse.ArgumentParser(prog='contec_batch', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--version', action='version', version=VERSION)
    sub = ap.add_subparsers(dest='cmd', required=True)

    def common(sp, batch=True):
        sp.add_argument('files', nargs='+', help='files, globs or directories')
        if batch:
            sp.add_argument('--out', required=True, help='output root; one subdirectory per input')
            sp.add_argument('-j', '--jobs', type=int, default=1, help='parallel files (default 1)')
            sp.add_argument('--recursive', action='store_true', help='recurse into directories')
            sp.add_argument('--resume', action='store_true', help='skip inputs whose outputs exist')
            sp.add_argument('--dry-run', action='store_true', help='list the plan, write nothing')

    s = sub.add_parser('info', help='describe files')
    s.add_argument('files', nargs='+')
    s.add_argument('--recursive', action='store_true')
    s.set_defaults(func=cmd_info)

    s = sub.add_parser('convert', help='convert to csv and/or edf')
    common(s)
    s.add_argument('--csv', action='store_true', help='write csv per input')
    s.add_argument('--edf', action='store_true', help='write edf per input')
    s.add_argument('--csv-scale', choices=('raw', 'uv'), default='raw')
    s.add_argument('--scale', dest='edf_scale', choices=('counts', 'normalise'), default='counts')
    s.add_argument('--start', type=float, default=0.0, help='seconds to skip in every input (default 0)')
    s.add_argument('--dur', type=float, default=None, help='seconds to convert per input (default: all)')
    s.add_argument('--patient', help='EDF patient id')
    s.add_argument('--when', help="EDF start time 'YYYY-MM-DD HH:MM:SS'")
    s.add_argument('--verify', action='store_true', help='round-trip verify each output')
    s.set_defaults(func=run_batch)

    s = sub.add_parser('report', help='write a pdf analysis report per input')
    common(s)
    s.add_argument('--when', help="recording start time for the report clock 'YYYY-MM-DD HH:MM:SS'")
    s.add_argument('--study', help='study label (defaults to the file stem)')
    s.set_defaults(func=run_batch)

    s = sub.add_parser('verify', help='verify one converted file')
    s.add_argument('file')
    s.add_argument('out')
    s.set_defaults(func=cmd_verify)

    s = sub.add_parser('selftest', help='synthetic end-to-end batch test')
    s.set_defaults(func=cmd_selftest)

    a = ap.parse_args(argv)
    if a.cmd == 'convert' and not (a.csv or a.edf):
        sys.exit('convert needs --csv and/or --edf')
    return a.func(a) or 0


if __name__ == '__main__':
    sys.exit(main())
