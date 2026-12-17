# JX: matched variations of soft area and content

Use the sealed **original JE parent** after JE and JP finish. No combination with the new heads. Smoke and plan never load TEST cases.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -u tools/run_ar_jx.py smoke --tag ar_jx_20261217 &&
python -u tools/run_ar_jx.py run --tag ar_jx_20261217
python tools/plot_ar_jx.py /root/autodl-fs/outputs_ar_jx/result/ar_jx_20261217
```

Start at frame zero. Encoder, recurrent state update, C0 and segmentation stay frozen in eval mode. The existing spatial maps generate eight native soft LV areas per clip. Do not use GT endpoints, duplicate paired observations or mix videos. At each mature arrival, take the last 32 native content vectors before adding temporal position. Correlate centered content with relative soft area deviations (denominator floor one pixel divided by 112²). The resulting 64-vector is scaled by TRAIN per-component RMS, first averaging squared values across each patient's reads and then patients, without centering across the population. Only gamma[64] updates. Constant area or content gives zero residual. Readout state adds 128 bytes, excluding weights, allocator and temporary activations.

Use JG's patient-equal L1 trainer, fixed natural TRAIN clips up to 192, batch 128, seed 42, AdamW .003 wd .01, 20 epochs patience 5. Last state resumes training. best.pt includes gamma, RMS and source hash. Lock earliest minimum VAL M on the 128 cohort, then score TEST even if the VAL gate failed. M is immediate MAE over 80/96/112/128, not error of mean5. Longer groups require matched complete prefixes; late covers 144–192. Positive error deltas mean worse. Report low/high strata separately. Require reductions ≥.03 overall and ≥.10 below 50, no loss >.05 at ≥50, first or mean5, unchanged segmentation and faster than dual. Report J separately, never as a replacement for the EF gate. Segmentation metrics reuse the verified frozen parent. Replay checks one full 128-frame prefix per split plus the unchanged parameter signature. No claim that area alone measures EF.
