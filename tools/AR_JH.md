# JH: within-tubelet detail

Only after the JM result and payload are verified. JH replaces the JF head; it never receives the corrected output of JF. Start a new head with identical JF initialization plus a fourth zero channel for (current minus paired grayscale)/2. Pair indices use the post-crop time axis. The last physical frame is duplicated only at end of stream, making its difference zero if unpaired.

```bash
python -u tools/run_ar_jh.py smoke --tag ar_jh_20261218
python -u tools/run_ar_jh.py run --tag ar_jh_20261218
python tools/plot_ar_jd.py /root/autodl-fs/outputs_ar_jh/result/ar_jh_20261218
```

Same JD three training views, 64 patients per update, 24 epochs max and patience 6 as JF. Recover last epoch with the same tag and protocol. Lock highest VAL mean patient Dice, earliest tie. Both masks use the same backbone, decoder, tubelet and JE prediction in a single pass. CPU dry runs and smoke do not open TEST. Formal VAL and TEST report patients and global Dice, phase by traced area, smaller ES group defined by the previous TRAIN cut at 647 pixels, and local offsets. Selection needs a gain of at least .02 percentage points over JF with no ED, ES or global drop above .02, unchanged EF and median 128-frame latency within 5% and below dual. Timing key JM denotes the JF comparator with JE projected FIFO. The model used for timing has only one contour correction. Distinct predictions are not proof of unlabelled-frame accuracy.
