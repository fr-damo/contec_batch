# What the output looks like

`../examples/` was produced by the commands below against three 20-minute excerpts of a
real recording, so the layout is visible without running anything.

```
contec_batch.py convert ../examples/in --out ../examples/out --csv --edf --verify -j 3
contec_batch.py report  ../examples/in --out ../examples/reports --when "2026-12-25 11:00:00" -j 3
```

```
examples/out/study1/study1.csv        samples, t_seconds, ch1_counts, ch2_counts, ch3_counts
examples/out/study1/study1.edf        3 signals, 250 Hz, counts
examples/reports/study1/study1_report.pdf
examples/reports/study1/study1_stats.json
examples/reports/study1/study1_beats.npy
examples/out/manifest.json            every input, its outputs, timings, verify result
```

`examples/full_record_report.pdf` is the same report over the complete 24 h file
(127 189 beats), and `examples/full_record_stats.json` its statistics.
