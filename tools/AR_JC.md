# JC: exact rescheduling, not a new trained candidate

Use the sealed JOD + JE state once JA has completed. All timing variants share the fixed positional table. No optimizer, new checkpoint or change to segmentation.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -u tools/run_ar_jc.py smoke --tag ar_jc_20261218 &&
python -u tools/run_ar_jc.py run --tag ar_jc_20261218
python tools/plot_ar_jc.py /root/autodl-fs/outputs_ar_jc/result/ar_jc_20261218
```

Each segment can be summarized in each of four slots independently of future images because C0 has no inter-token attention before pooling. Store weighted means and log partition functions, merging on the same scale. Folded state stores retirement history H, three slot-zero summaries D, U = previous slot-two plus preceding slot-one, V = previous slot-one. Read out from H, D[0], U and current slot-three. Divide historical mass by count at readout only. Retire D[0] into H at original mass and update U,V simultaneously. The unbalanced option implements JA arithmetic only, not another scored model.

Original JE keeps four repeated 16×384 descriptors; projected holds only three past native 8×64 projections; folded holds six 65-value summaries. In FP32 including S the persistent tensor totals are 100100, 7940 and 3096 bytes. Excludes counters, weights, shared positions and temporary buffers. Results include synchronized interleaved dense FP32 timings with 21 measured repetitions and per-step allocator peaks, not a claim of total memory savings or speedup.

All mature EF arrivals through the final complete L16 are checked against the original JE implementation. Full VAL must match to 1e-4 pp, including prior saved rows through 256. Formal TEST repeats the equivalence check only after locking, smoke never loads TEST. All schedules consume the same emitted masks by construction. Independent dense passes on real 128/256 sequences also require identical hard masks. Report timing tradeoffs even if folding is slower.
