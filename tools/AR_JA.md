# JA: each retired segment retains its own attention mass

After JF, retrain just one EF readout from the same frozen JOD and initial C0 as JE. Do not use JE as a warm start. Reuse JE's extraction batch, two views, deterministic schedules, optimizer, epoch limit and stopping rule. Rebuild descriptors in memory.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -u tools/run_ar_ja.py smoke --tag ar_ja_20261217 &&
python -u tools/run_ar_ja.py run --tag ar_ja_20261217
python tools/plot_ar_je.py /root/autodl-fs/outputs_ar_ja/result/ar_ja_20261217
```

Only change: log mass of the old pool no longer has log(count) subtracted during the read. Retire one segment in its true oldest positions after each mature output, without counting overlapping windows. The first two predictions agree with JE at initialization only. The bounded mean plus log mass still occupies 260 tensor bytes.

Use the earliest minimum natural VAL immediate MAE at 80–128 on 1131 cases. Check every saved VAL observation of the four reference columns against the earlier archive to within .001 pp. No TEST cohort in plan/smoke. Only evaluate TEST after the checkpoint and development decision are locked.

Require VAL M within +.01 of JE, lower 128-frame error, at least .03 lower MAE at 144–192 among matched 192 cases and better than cumulative, first and ≥50 M within +.05, <50 M within +.10. Masks stay fixed and the joint stream must remain faster than the two independent models. No exponent tuning.
