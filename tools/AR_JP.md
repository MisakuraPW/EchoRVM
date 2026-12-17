# JP: change only the segmentation training objective

After the JE results are sealed, use the same chosen JD or JOD reference. Start from its **pre-adaptation** joint weight, not from its trained decoder or a JT/JE head. Reuse JD views, ordering, initialization and selected micro-batch. The only change is a paired penalty. No change to deployed computation.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -u tools/run_ar_jp.py smoke --tag ar_jp_20261217 &&
python -u tools/run_ar_jp.py run --tag ar_jp_20261217
python tools/plot_ar_jd.py /root/autodl-fs/outputs_ar_jp/result/ar_jp_20261217
```

Prior seals and hashes are checked before extraction. No TEST cohort in plan/smoke. Each TRAIN patient retains the original foreground/background soft Dice. Order both frames by annotated area only. For predicted soft areas compute g=1−small/max(large,32) with no clipping; for positive distinct labels compute the actual ratio. Add 0.15×SmoothL1(beta=.03) on the fractional difference, zero for empty or tied targets, mean over **all** patients. The full model is exported but only the segmentation decoder updates. Resume with the same command.

Earliest maximum natural VAL patient Dice wins. Full real-stream TEST runs afterwards even on failure. The hard-mask report uses a one-pixel denominator floor solely to keep empty predictions finite and counts empties separately. Only positive distinct annotations enter ordered geometry results. Rates use fractions, g errors and ordered Dice are percentage points, area errors use pixels, ordinary patient/global Dice are fractions. This is change in projected area, not clinical EF. Primary geometry and Dice gates use all natural VAL cases, not only the matched ≥128 cohort. EF drift aborts delivery. JP cannot be presented as combined with JT/JE.
