# VisDrone test-dev bootstrap and timing statistics

From the study code directory, run with the existing Windows Python 3.11
installation. The progress logs go to `F:\codex_tasks\2026-11-20_cstats`.
Use the worker counts below as a starting point while other jobs are active.

```powershell
Set-Location -LiteralPath 'F:\在研项目\UAV缺陷SCI\code'
$py = 'C:\Users\Administrator\AppData\Local\Programs\Python\Python311\python.exe'
& $py -B -X utf8 cache_build.py --mem-check
& $py -B -X utf8 cache_build.py --workers 2
& $py -B -X utf8 bootstrap_gz.py --a results_multi/test-dev/T1s42/clean/s401/H0 results_multi/test-dev/T1s43/clean/s401/H0 `
    --b results_multi/test-dev/T0s42/clean/s401/H0 results_multi/test-dev/T0s43/clean/s401/H0 `
    --output results_multi/bootstrap/C4_clean_reference
& $py -B -X utf8 cstats.py --parity
& $py -B -X utf8 cstats.py --workers 1
& $py -B -X utf8 timing_stats.py
```

Run parity once the four clean caches and the original bootstrap's
`results_multi/bootstrap/C4_clean_reference/summary.json` exist. The check
compares every numeric field and undefined (`null`) statistic exactly in
the two C4_clean summaries. It prints PASS or exits with status 1 and lists
the differing fields. The main run reuses a completed parity comparison
and any other comparison with both outputs present.
Cache builds skip published caches. GT checks compare SHA-256 digests of
canonical JSON within each pair. Preflight also checks the ordered image
list and sequence prefixes across the comparison and the defect seed and
inference size within each pair. Start a single invocation of each job
and check its exit status before running a dependent command. Table files
are created exclusively.

The grid has **844 caches** and **145 accuracy comparisons** across **1,850
matched pairs**. C5 is represented by the C2 rows for `row3_1` and
`mixed_1`. COCO results and resamples go to
`results_multi/cstats/<name>/` and the accuracy tables go to
`results_multi/cstats/cstats_table.csv` and `.md`. Latencies in those
comparison summaries come from the interleaved test-dev runs for parity
with the original bootstrap. Use `timing_table.csv` and `timing_table.md`
for the separate timing pass, which yields 142 individual cells and 169
paired mean differences on the 403-image subset.

Estimate cache build wall time as
`uncached folders × (2.5 min + compression/write time) / cache workers`
before contention. For all 844 folders, the matching work is about 35.2
worker-hours. Estimate accuracy resampling wall time from measured
seconds per pair-draw. For a fresh run it is approximately
`2000 × [(1178 / effective workers) + 672] × seconds per pair-draw`, plus
cache reads and output time. Each pair-draw scores both arms. The 672 pooled
pair-draws per replicate run serially. Timing statistics read 142 timing files
and resample one shared image subset 2,000 times.

The memory check rebuilds and serializes the T0s42 clean s401 H0 cache
without publishing it. It reports the uncompressed pickle size and, with
`psutil`, the Windows process peak working set (RSS). With `tracemalloc`,
it reports peak traced allocations, which can be lower than RSS.
Use the measured peak to size the cache worker pool and allow headroom
for larger result folders and other jobs.

Every accuracy comparison loads and releases one matched pair at a time.
It reuses the original seed and sorted sequence-prefix draws for every pair.
For each draw, the mean sees the same contiguous float64 matrix in the
same pair order as the original NumPy reduction before the original
percentile function runs. The summation order is preserved.

Each comparison logs an estimate of peak retained arrays per worker before
loading payloads. It is the largest pair's array bytes plus about
`0.107 MiB × pairs + 0.0153 MiB × clusters`. The 168-pair comparison
therefore uses about 18 MiB for pair results plus the cluster draws and two
caches. Budget extra for the interpreter, Python objects and transient
scoring allocations. Pooled tasks run one at a time after the worker pool exits.
