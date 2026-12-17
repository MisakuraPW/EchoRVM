# JOD: adapt a single eligible shared decoder

After verified JO and JO2 results, use natural VAL only. Require M <= B1 +
0.05 pp and faster batch-one shared median than the dedicated pair. Lower
J wins, preferring JO for a tie. Skip if missing or worse J than JS1 without
a lower M. This rule does not replace either previous promotion decision.
Validate both model identities including reconstruction of the preset
two-epoch mean. Use the selected parent once, not an ensemble.

```bash
export OMP_NUM_THREADS=2
python -u tools/run_ar_jod.py plan --tag ar_jod_20261217
python -u tools/run_ar_jod.py smoke --tag ar_jod_20261217
python -u tools/run_ar_jod.py run --tag ar_jod_20261217
```

No additional pretraining. The training cache, decoder including positions,
view rotation and selection code are JD's (see AR_JD.md). Resume with the
same tag. The natural trajectory and the fixed start at seven must preserve
parent EF for every report, not just the five early ones. Check patient
Dice improvement over that parent, J <= 1 and real speedup on VAL. Report
the original JD and dedicated models separately. The paired shifted subset
is descriptive, not an independent selection set. TEST is mandatory after
locking. Run tools/plot_ar_jd.py on the verified JOD result folder.
