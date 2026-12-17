# JS1: two ongoing outputs from a single trajectory

Use only after S1 and E-age/E2 have completed on the original host. No new
self-supervision. Reuse the actual December 6 shared FT, VAL best epoch 12,
not two task-specific backbones. Reinitialize AdamW, not its progress.

```bash
export OMP_NUM_THREADS=2
TAG=ar_joint_stream_20261217
python tools/run_ar_joint_stream.py plan --tag "$TAG"
python -u tools/run_ar_joint_stream.py smoke --tag "$TAG" &&
python -u tools/run_ar_joint_stream.py run --tag "$TAG"
```

A repeated command uses the durable epoch boundary; checkpoint, optimizer,
RNG and protocol identity live separately from results. No TEST labels in
plan or smoke. Store outputs under outputs_ar_joint_stream/{ckpt,result}/TAG.

Patient union from the original manifests; missing supervision is masked.
One coherent A4 trajectory from source zero. Keep full L16 clips up to the
later of the last supervision clip and the last complete EF read through
128 frames. Final EOS repeat for segmentation only, no padded EF. Average
per-patient absolute EF errors at 64:16:128 and soft two-class Dice errors
at actual annotations separately. Average each over the eligible subset of
each 16-patient optimizer batch (including final remainder); multiply by
0.5/4 and 0.5/0.08. A missing whole task contributes zero. LR 1e-5 backbone
and EF, 3e-5 segmentation, WD .01, constant, BF16, norm 1. Up to 16 epochs,
patience 5. No teacher, state intervention, or extra network.

FP32 natural validation scores the full video (all real masks; repeated
tubelet prediction counted once per actual annotation). M is the average
of per-patient MAE for reads 80/96/112/128 in the 1131 complete cases;
D is mean patient Dice in percent in all 1288 segmentation cases. Lock
one checkpoint at earliest minimum of max((M-M_B1)/.05, (D_ref-D)/.10).
Anchors are archived VAL B1 and S1 only if it passed the prior natural
VAL gate, otherwise S0. J <= 1 is an engineering tolerance only. Evaluate
the old shared FT directly on VAL as a starting point. Locked JS1 gets
complete VAL and TEST, aligned EF/patient Dice intervals (5000 bootstrap
draws, seed 20261215); no TEST tuning. Only summary data for TEST.

Timing: FP32 single video, first 128 frames, all 16 masks per update and
five EF reads, synchronized after each L16. Resident models are measured
in turn; report allocated peaks, not device-wide memory. Counts include
inactive MAE weights. No claim of a 2x speedup from call counts. Run
`python tools/plot_ar_joint_stream.py RESULT` on the local pure results.
