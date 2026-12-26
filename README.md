# contec_batch — Contec 9803 Holter toolkit

Converts raw Contec 9803-family Holter files to CSV and/or EDF and can generate a PDF
analysis report for each one. Built for batch work: every input gets its own output
directory, and the run is driven by an argument list, a glob, or a directory tree.

Nothing is ever written next to the source file.

## Requirements

Python 3.10+ and numpy. `pymupdf` and `ffmpeg` are only needed for `report`
(`ffmpeg` renders the plot images). `edfio` is only needed for EDF verification.

```
pip install numpy pymupdf edfio
```

## Quick start

```
./contec_batch.py info  /data/in/                     # what is in these files
./contec_batch.py convert /data/in/*.BIN --out /data/out --csv --edf --verify
./contec_batch.py report  /data/in/ --recursive --out /data/reports --when "2026-12-25 09:43:20"
```

```
/data/out/study1/study1.csv
/data/out/study1/study1.edf
/data/out/manifest.json
```

Intermediate files are written as `<name>.part` and renamed on success, so a crash
never leaves a half-written file with a real name.

## Commands

| command | what it does |
|---|---|
| `info FILES...` | header, duration, channel statistics, embedded event flags. Reads only. |
| `convert FILES... --out DIR (--csv and/or --edf)` | converts each input into `DIR/<stem>/<stem>.<ext>` |
| `report FILES... --out DIR` | decodes, detects beats, measures, writes `DIR/<stem>/<stem>_report.pdf` plus `_stats.json` and `_beats.npy` |
| `verify FILE OUT` | re-reads a converted file and compares its first 250 samples with the source |
| `selftest` | builds three synthetic files and runs the full batch four ways |

### Batch options

| option | meaning |
|---|---|
| `--out DIR` | output root, required; one subdirectory per input |
| `-j N` | process N files in parallel (default 1) |
| `--recursive` | descend into directories |
| `--resume` | skip inputs whose requested outputs already exist and are non-empty |
| `--dry-run` | print the input-to-directory plan and stop |

Inputs may be paths, quoted globs, or directories. Duplicate basenames get `_2`,
`_3`, ... so two `ECG_WAVE.BIN` files from different studies never overwrite each
other.

## Scales

`convert --csv-scale raw` (default) writes ADC counts, which is the honest unit —
these files carry no calibration. `--csv-scale uv` and `--edf --scale normalise`
apply per-channel gains derived from the recording itself, for display. `--scale
counts` is the EDF default; only use `normalise` when the receiving program cannot
be told to scale.

## Report options

`--when "YYYY-MM-DD HH:MM:SS"` sets the recording start, which drives every clock in
the report; without it times are relative. `--study` labels the study (defaults to
the file stem). Each report marks itself as an independent re-analysis, states its
method and its limitations, and carries `[own method]` on the sections a vendor
patient report does not contain (ST, signal quality, arrhythmia proxies).

Reports are supplementary to a vendor analysis, not a replacement. Each is nine pages:
cover with summary, method and contents; per-unit summary table; rate trend with day
against night; R-R histogram and Poincare with HRV indices; ST per unit; signal quality
per unit with the worst stretches named; two pages of example strips; findings, limits,
actions and a reproduce box.

`examples/` holds three 20-minute excerpts with the output of both commands, so the
directory layout and the report are visible without running anything.

## Manifest

Each run writes `DIR/manifest.json`: version, command, every option, every file with
its outputs or its error, and timings. A failed file never aborts the batch — it is
recorded and the exit code becomes 1 (2 if a verification fails).

## Layout

| file | role |
|---|---|
| `contec_core.py` | block geometry, decoding, statistics, CSV/EDF writers, verification |
| `contec_analysis.py` | beat detection, per-unit rate and quality, HRV, ST |
| `contec_report.py` | PDF builder |
| `contec_batch.py` | CLI, discovery, batching, manifest |

## Format notes

512-byte block = 4-byte counter `0x01000000 + n`, marker `31 f0 30 00`, then 36
slots of 14 bytes; each slot holds three 12-bit big-endian samples plus 8 unused
bytes (event flags in the first and last block). 250 Hz, 3 channels, mid-scale
about 2048. Unknown blocks are reported by `info` rather than silently skipped.

## Limits

- No ectopic classification, no J-point delineation, no frequency-domain HRV.
- Absolute voltages are approximations; timing is exact.
- The detector self-tunes per file (template from the quietest stretch) and lands within
  about 3 % of a hand-tuned run on the same record; extremes and beat-level detail can
  differ by more. Counts are not comparable across versions.
- EDF verification needs `edfio`; without it `--verify` passes EDFs through as-is.
