# S1: matched natural-stream segmentation

Use a fresh checkout, after E1. No EF weights, cross-patient state or
pretraining. Requires the existing Stage A segmentation FT48 and A-R SSL400
artifacts plus the full coverage manifest on the original server mount.

```bash
export OMP_NUM_THREADS=2
TAG=ar_natural_seg_20261217
python tools/run_ar_natural_seg.py plan --tag "$TAG"
python -u tools/run_ar_natural_seg.py smoke --tag "$TAG"
python -u tools/run_ar_natural_seg.py run --tag "$TAG"
```

One patient per sequence from frame 0; never restart at a label. Preserve
the old preprocessing and segmentation decoder transfer. A4 zoom acts
jointly on both mask channels. No temporal resampling. Train only through
the clip containing the final trace (not just that frame). Repeat the final
real frame at physical video end to complete an L16, never score padding.
Each trace contributes the mean foreground/background soft Dice loss,
smooth 1e-5; average traces within patient, then patients. No labels means
no supervision (5 TRAIN cases). One epoch = 7460 patients / 14920 targets.
Shrink packed batches at cine boundaries; recompute graph above 40 clips
per micro-batch or according to the throughput trials. Compare B=16 patient
updates (normally 32 masks), LR .0001, AdamW, up to 32 epochs, patience 6,
min-delta .0001 at full natural VAL. Resume with unchanged run command.
This changes both exposure and training schedule vs original FT48.

Select S1 by patient Dice on the entire natural VAL cohort (BF16, decode
only target planes). S0 is the sealed FT48. At lock, rerun both on VAL
and TEST using FP32, decoding all eight real or terminal-padded tubelets
in each clip. One prediction covers two adjacent frame positions.
Report exact sparse vs dense label disagreement on the audit panel. A
difference must be disclosed, not treated as an exact match. ED/ES are
post-hoc larger/smaller annotation-area proxies. Intervals resample whole
patients with replacement (5000, percentile, seed 20261215). Compare
within this protocol only, not to the historical multi-position Dice.

The VAL decision requires >=0.10 pp gain in patient Dice, no more than
0.05 pp global loss and no more than 0.15 pp loss both before and from
source frame 64. No TEST-based selection. Frame waiting time to clip end
excludes compute and assumes EOS is known. GPU timing excludes I/O.
S1 and the EF arms use **different fine-tuned backbones**.

Use /root/autodl-fs/outputs_ar_natural_seg/result/$TAG for S1/status.json,
S1/metrics.csv and natural/{decision.json,val_frames.csv,val.json,test.json};
weights live separately in ckpt. Export aggregate TEST only. Run
`python tools/plot_ar_natural_seg.py <result-directory>` on downloaded results.
