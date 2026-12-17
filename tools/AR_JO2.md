# JO2: one fixed training-cycle parameter mean

Run only after both JO endpoint directories are sealed. This does not train,
alter, or extend JO. If an odd winning epoch has no mate because training
ended, use the preceding epoch and the winner; if only one epoch exists skip
the run. Otherwise use (1,2), (3,4), etc., containing the locked JO winner.

```bash
export OMP_NUM_THREADS=2
python -u tools/run_ar_jo2.py smoke --tag ar_jo2_20261217
python -u tools/run_ar_jo2.py run --tag ar_jo2_20261217
```

FP32 mean over trainable real model parameters only. No EMA, validation
neighbor selection, prediction ensemble or extra loss. Identical buffers and
frozen values required. The original JO and its mean run on the same patients
at both starts. VAL decision uses only origin 0: J <= 1 and lower than JO,
and lower latency than separate models. The s=7 panels are sensitivity
diagnostics only. TEST is mandatory after locking. No TEST rows in the result.
Use tools/plot_ar_jo2.py on the verified result folder to plot the comparison.
