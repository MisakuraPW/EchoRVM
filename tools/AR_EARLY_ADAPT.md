# E-age and E2 / register before replay

Run only after the sealed B1 and E1 FP32 endpoints, in an independent checkout
and with an idle GPU. No extra SSL, segmentation or counterfactual state ablations.

```bash
export OMP_NUM_THREADS=2
TAG=ar_age_20261217
python tools/run_ar_age.py plan --tag "$TAG"
python -u tools/run_ar_age.py smoke --tag "$TAG" &&
python -u tools/run_ar_age.py run --tag "$TAG"
```

The same command resumes the queue. Keep one tag per immutable protocol.
The plan and smoke use development data only. Smoke exercises the age branch
regardless of eventual selection. Formal outputs: outputs_ar_rolling/result/$TAG
with separate ckpt tree. Use tools/plot_ar_rolling.py RESULT --arm E2 --parent B1_RESULT.

## Age
Replay B1 epoch 13 and E1 epoch 13 on the same first 64 real frames each;
within each network both readouts share one trajectory. Age uses sinusoid
slots 32:64 or 16:64 on real 32/48 descriptors. No frame padding. Verify
original FP32 prefix predictions to 0.001 pp and raw outputs bitwise at 64.
Retain sealed full-window and mature results: no post-warmup change.
Only B1 VAL (1279 patients) can select age for E2. Require mean of the two
early MAEs to improve by at least 0.05 pp, neither worse by >0.03 pp, and
the safety check below. Skip E2 if selected age puts both within +0.10 pp
of original B1@64 and neither early MAE regresses in either safety group.
Always report both locked age variants on TEST after the decision, including
E1 as a transfer check, not for selection.

## E2
Otherwise use one end-to-end adaptation from B1 epoch 13. SSL400 constructs
the architecture only; B1 strictly replaces all weights. Fresh AdamW at 2e-6,
no EMA; B1 data epochs 14-21 (offset 13), same deterministic window and
augmentation rules, not a claim of identical optimizer, dropout or execution
grouping. Check per-epoch window digest. Effective batch 32, up to eight
epochs, patience four. Weight on mean 32/48 L1 increases 0.05 per epoch up
to 0.25; remainder on within-patient mean mature L1. Fixed selection on
1131 real 128-frame VAL videos: 0.125 each early MAE plus 0.75 MAE of five
mature predictions averaged first. Earliest minimum. Lock once, score FP32
VAL then TEST; keep standard single/five windows separate from continuous
reads. The 48-frame MAE must be within +0.10 pp of original B1@64, and
mature mean-five and instantaneous 2-5 MAE may each regress by at most 0.05
pp vs B1. Report 32 as well. This is additional training, not isolated causality.

Both new candidates must satisfy a guardrail on VAL only: relative to original
B1 direct early reads, the mean of 32/48 MAEs may regress by at most 0.20 pp
in each of EF <50 and EF >=50. Also report <40 and 40 to <50, signed bias
(prediction minus reference), and paired patient percentile intervals
(5000, seed 20261215). EF labels never select a readout at inference.
