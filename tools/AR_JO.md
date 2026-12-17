# JO: alternate the capture origin during shared natural-stream adaptation

Independent of JD, J6 and JG. Initialize both heads and backbone from the same
archived joint epoch 12 used by JS1. Maintain JS1's task exposure, patient
order, optimizer, seed, full VAL selection and early stopping. Never reset
state before a trace. For each TRAIN patient, seed a phase and alternate
zero and uniform integer starts 1..min(15, earliest trace if any, T-K).
K is 16 times the smaller of 8 and floor(T/16) if EF is supervised, else
zero. Revert to zero when necessary. Only the physical end can cause
right-padding, and no padded EF read is admissible. The A4 seed stream
is independent of the shift. Each metrics row includes the start histogram,
shift and odd counts, patient-order and origin hashes, and exposure totals.

JO-only persistence exception after verifying the JS1 recipe: pin the full
model state of every completed epoch 1..16 (up to about 1.9 GiB on server).
Require 14 GiB free for a formal run, including a 10 GiB reserve. Early
stopping still applies. No averaging or secondary selection is performed.

```bash
export OMP_NUM_THREADS=2
python -u tools/run_ar_jo.py plan --tag ar_jo_20261217
python -u tools/run_ar_jo.py smoke --tag ar_jo_20261217
python -u tools/run_ar_jo.py run --tag ar_jo_20261217
```

Run only after prior arms finish and seal results. Smoke never opens TEST.
Reuse the same tag to resume. The main endpoint is s=0 locked by JS1's J,
with independent B1/S0 references and paired JS1. The sensitivity stage
has its own completion marker; fixed s=7 has no influence on selection.
Both origins must support the same five mature reads (T >= 135) for EF,
or both source traces for Dice. At s=7, 64 arrivals mean frames 7..70.
Dice variability is the absolute difference in scores against the same
trace, not overlap between predicted masks. Visible content and past
context both change. Stability alone is insufficient.

Pure results: outputs_ar_jo/result/TAG/{JO,joint_stream,sensitivity}.
Weights remain in ckpt. Plot using python tools/plot_ar_joint_stream.py
RESULT_DIRECTORY --arm JO.
