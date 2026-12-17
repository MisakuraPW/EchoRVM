# JF: frame-specific correction of soft mask boundaries

Run after JX, JP and JE seals. Preserve the original JD/JOD base; never add JX to JF. Inspiration: the coarse prediction and local detail principle of [PointRend](https://arxiv.org/abs/1912.08193), not a reproduction. This implementation operates on the full native pixel grid with no sparse point sampler.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -u tools/run_ar_jf.py smoke --tag ar_jf_20261217 &&
python -u tools/run_ar_jf.py run --tag ar_jf_20261217
python tools/plot_ar_jd.py /root/autodl-fs/outputs_ar_jf/result/ar_jf_20261217
```

Only the 817-parameter residual updates. At each L16 the original eight planes are decoded once. Each real frame uses its own grayscale signal, local contrast and original foreground probability. A 5×5 probability range gates the correction. Only the hard mask is identical at initialization: clipping the original margin changes the probability. Strict positive margin denotes foreground. Scores ignore replicated padding. No target location is supplied to the refiner. Derived area is not fed to EF.

Cache annotated frames, labels and margins in memory on the original three JD views. Edge-weighted BCE divided by the per-frame edge mass (minimum 1); equal weight for each pair. Seed 42, AdamW .001 wd .01, norm 1, 64 patients, 24 epochs, patience 6. Maximize natural VAL patient Dice, earliest tie. Smoke never builds TEST labels. Formal evaluation after lock always includes TEST. The shared EF output is common to both masks by construction; verify the frozen signature, 128-frame replay and original aggregate. Small ES is descriptive, defined using the lower quartile of smaller distinct original TRAIN mask areas.

VAL acceptance: patient Dice +.03 percentage points or more, declines no greater than .02 pp in global or either annotated area-defined phase, unchanged EF, p50 128-frame time ≤115% of parent and faster than two models. Measure all 16 masks per clip and ongoing EF, not just annotated frames. Do not infer motion accuracy from the existence of two distinct contours.
