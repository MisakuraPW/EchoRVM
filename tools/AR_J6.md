# J6: fused mid-layer segmentation exit

Only if JD misses the natural VAL Dice tolerance alone and after JG finishes.
An isolated new run starts at JS1 epoch 4, not at JD or JG. Train the JD
decoder on its original three-view schedule, plus one scalar (AdamW 0.001,
no decay, initial zero). The input is the normal final feature plus alpha
times non-affine channel LayerNorm of the input to block seven. That input
already includes history fusion when a preceding clip exists. No changes to
state updates or EF. The temporary feature pair never enters the next clip.

```bash
export OMP_NUM_THREADS=2
python -u tools/run_ar_j6.py plan --tag ar_j6_20261217
python -u tools/run_ar_j6.py smoke --tag ar_j6_20261217
python -u tools/run_ar_j6.py run --tag ar_j6_20261217
```

Target grids stay in host memory, not on disk. Resume via the same command.
Seal the earliest highest cached VAL patient Dice checkpoint and check dense
replay. Verify paired JD trajectories on VAL and TEST, same EF, real speedup
vs two-model median and J<=1; require better VAL patient Dice than JD.
The S0 pair is a VAL-only alignment to the archived JS1 reference table.
Do not transfer JG metrics to a changed decoder. Use tools/plot_ar_j6.py
with the verified result folder. Weights under outputs_ar_j6/ckpt require
Tap and Exit wrappers, not the original plain decoder key layout.
