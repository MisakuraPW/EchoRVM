# JG: soft area in a shared causal EF readout

Run serially after JD (or after the verified JS1 VAL gate excludes JD).
Use the sealed JD only if adopted by its VAL decision, otherwise JS1.
No T2, second encoder, post-hoc adjustment, human trace or EF group input.

```bash
export OMP_NUM_THREADS=2
python -u tools/run_ar_jg.py smoke --tag ar_jg_20261217
python -u tools/run_ar_jg.py run --tag ar_jg_20261217
```

Each arriving L16 contributes eight foreground probability means, not
sixteen duplicate areas. Over the four most recent clips, g is the relative
difference of the largest-four and smallest-four means. This is a predicted
area range proxy, not EF or a delineation of cardiac phases. Standardize g
using TRAIN patient-equal moments. Add z times one trainable 64-vector to C0
after attention pooling. Only that vector is optimized. Patient-mean L1 in
pp over complete 64:16:128 prefix reads. First lowest VAL instantaneous MAE
on reads 2-5 locks the head. Full-prefix and all eligible cohorts are separate.
TEST after lock only. Shared segmentation reused from the same parent hash.

Resume via the same command; in-memory feature caches are recomputed.
The checkpoint under outputs_ar_jg/ckpt requires the exact parent SHA and
includes normalization. Run python tools/plot_ar_jg.py on the verified result
folder. Compare the additional readout overhead in-process; the two-model
time is the previously measured same-device reference, not a fresh race.
