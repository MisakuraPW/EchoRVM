# JD: decoder-only follow-up to JS1

Run only after JS1 and T2 have finished and the JS1 VAL replay is verified.
No T2 weights enter JD. The gate uses JS1 natural VAL instantaneous MAE on
reads 2-5 (<= B1 + 0.05 pp), patient Dice (< S0 - 0.10 pp), and faster median
128-frame dense shared inference. This is an engineering threshold, not a
non-inferiority test.

```bash
export OMP_NUM_THREADS=2
python -u tools/run_ar_jd.py plan --tag ar_jd_20261217
python -u tools/run_ar_jd.py smoke --tag ar_jd_20261217
python -u tools/run_ar_jd.py run --tag ar_jd_20261217
```

Each TRAIN patient supplies both real masks per epoch. Phase seeded rotation:
original, coherent A4, coherent A4 with a uniform odd start up to min(first
trace,15), fallback zero. Rebase trace indices before encoding; only physical
EOS may be padded. Each view starts with fresh state. The in-memory FP32 cache
contains only the two target grids per view. Rebuilt on restart, never saved.
No extra trainable layers. AdamW on all original decoder parameters including
positions, 32 patients/update, norm 1, constant 3e-5, wd .01. Select first
highest VAL patient Dice (18 epochs, patience 5); re-run dense VAL and TEST
from frame zero. Compare unchanged EF trajectories and actual shared latency;
report joint tolerance on VAL using JS1's original B1/S0 anchors. Neither
improved segmentation nor a causal effect of frame offset is assumed.

Same run command resumes last completed epoch. Outputs in
`/root/autodl-fs/outputs_ar_jd/{result,ckpt}/<tag>`. To plot a verified
result directory: `python tools/plot_ar_jd.py <result_directory>`.
