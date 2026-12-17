# JV: centered single-key readout

Run after sealed JC on the MAE instance, in a fresh checkout. No process should be using the GPU.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python tools/run_ar_jv.py plan --tag ar_jv_20261218
python tools/run_ar_jv.py smoke --tag ar_jv_20261218
python -u tools/run_ar_jv.py run --tag ar_jv_20261218
```

The formal command resumes the last complete epoch under the same tag, source signatures and protocol. No TEST in plan/smoke. Outputs under /root/autodl-fs/outputs_ar_jv/{result,ckpt}/TAG. JV.pt is a delta requiring the recorded JOD and JE parents. For local curves: python tools/plot_ar_jv.py RESULT_DIR.

Only the 384 coefficients z are learned. One previous key, one centered per-token factor on the block-6 history residual, no multiple slots. No factor for the first L16. The cross term alone had no token variation; later nonlinear layers need not be uniform. Training uses natural JS1 streams, real EF reads up to 128 frames and all real segmentation targets; shorter tails are filled on the right for segmentation only. The four most recent segments use original C0 positions; retired evidence uses JE average mass. A4 is shared across each video and its masks. Both losses normalize over their own eligible patients per effective batch of 16. Frozen modules stay in eval; no truncation of gradients. AdamW .003, decay .01, norm 1, seed 42; max 8 epochs, patience 3.

Select earliest minimum worst deficit relative to the two sealed VAL anchors, in units of .03 percentage points. M is per-patient mean absolute error at arrivals 80,96,112,128 in real 128+ videos. Dice is the patient mean across the two traced frames in the full segmentation population. The original B1/S0 joint tolerance remains separate. See protocol.json and decision.json for precommitted selection and deployment guards. Lock before full TEST regardless of promotion. In segmentation paired records S0/S1 are column aliases for JE/JV, not historical run names; ED/ES are larger/smaller traced frames. Gate diagnostics weight noninitial clips equally, including final right-filled segmentation tails, and are descriptive only. No claim of causal necessity or improved SSL.
