# JQ: real-time FIFO dispersion

Run only after JH is sealed. No JH parameters, no JA, no new pretraining. JM (balanced JE, JOD encoder and JF contours) is the single matched comparator. Inspired by statistical pooling (Okabe et al., https://arxiv.org/abs/1803.10963), not a replication or novelty claim.

```bash
python -u tools/run_ar_jq.py smoke --tag ar_jq_20261218
python -u tools/run_ar_jq.py run --tag ar_jq_20261218
python tools/plot_ar_je.py /root/autodl-fs/outputs_ar_jq/result/ar_jq_20261218
```

Use the same tag for epoch recovery. JQ.pt is an EF head delta relative to the JM bundle: load the JM model, replace its ef module by research_pipeline.ar_jq.Readout populated with the head state (including mu and scale), set eval and move it to the deployment device before constructing Live. Only projected deployment is supported. Full 16-frame pushes and terminal flush as in AR_JM.md. First EF at 64, no new EF for a partial tail.

Train the JOD C0 plus a 64x64 zero-initialized matrix, using the unchanged JE optimizer and order. The extra linear input to the hidden activation is standardized dispersion of 32 native pre-position descriptors over the most recent four segments. No extra per-patient history. Calibration uses unaugmented TRAIN, equal patient then equal read weight, frozen initial projection. This measures feature variation, not direction or a clinical contractility measurement.

Earliest minimum VAL M locks the sole checkpoint, then all formal TEST metrics regardless of acceptance. Unchanged JF spatial prediction is emitted once in the shared comparison. The JM column in val_ef.csv is the comparator; parent in the prefix summary is its alias. Full-video mean_all uses the arithmetic mean of all currently available instantaneous readings at completion, with no padding. No tuning on TEST.
