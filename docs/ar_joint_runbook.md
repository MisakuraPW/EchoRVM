# A-R shared-state joint fine-tuning

```bash
python -u tools/run_ar_joint.py plan --tag ar_joint_20261206
python -u tools/run_ar_joint.py smoke --tag ar_joint_20261206
python -u tools/run_ar_joint.py run --tag ar_joint_20261206
```

Only one formal training arm. The pinned independent A-R SSL400 is the sole
pretrained initialization, not M, J-EF, or a mix of the separate FT encoders.
A single L16 encoder reads the previous 384-dimensional S after block 6 and
writes one next S. EF uses the original C0 head over the 64 recent frame
descriptors; segmentation uses the original transferred patch decoder and the
observed target grid. Two readouts do not create task-specific state updates.
The SSL reconstruction decoder itself is idle. A matching source window is
encoded once within its microbatch, including when both tasks have a label.

One optimizer step uses both tasks, 16 EF/seg pairs before microbatching.
There are 8,108 independently drawn pairs per epoch. EF uses legal dense W64;
segmentation cycles over the original balanced-position annotation pool,
including recovered short windows and legal original trace labels inside EF
draws. Missing labels are not synthesized. Canonical source-window keyed A4
augmentation lets matched EF and segmentation pixels use the same transform.
The boundary windows exactly replay the original first-frame repeats to fill
L16; metadata distinguishes copied frames and real targets. No copied frame
is a supervised target. True-history states reset on each window.

The optimizer is AdamW at a common constant `3e-5`, WD `.01`, clip norm `1`,
seed `42`. The loss equally weights EF L1 in percentage points and the
calibrated soft-Dice loss after fixed means measured on a seeded TRAIN-only
panel. GPU probes tune only execution. The full schedule is at most 16 epochs,
with complete VAL every two epochs and patience four validation checks. The
first minimum of `0.5*(EF_MAE/3.9135 + (1-patient_Dice)/(1-.926575))` selects
one checkpoint for both heads. Each epoch publishes a loss/score trace and
is durable for resume. Keep the same version, command, and tag when resuming.

Preflight compares fixed exits to the original streamer, checks the no-history
first clip, performs two disposable updates, and separately measures nonzero
reader/writer gradients from EF and segmentation. The formal model starts
clean from the original SSL400. Smoke does not open TEST. After the lock,
formal evaluation reports full true-history VAL/TEST EF single/five-window
MAE and coverage-corrected patient/global Dice. The historical independent
heads are descriptive references, not matched-budget causal controls.

The full VAL history audit changes only the S passed to the reader. A
different patient's donor is matched on real/padded context length and its
state at the same arrived prefix is recorded by a separate natural forward.
Writer prior, pixels, and FIFO all belong to the recipient. Subsequent
recipient features and updates can naturally propagate the intervention.
Unmatched windows use normal reads; the first clip cannot change. Report
patient-level matched differences before and after conditioning on a genuine
intervention, without claiming this compares against a no-R model.

`result/`, `ckpt/`, and ZIP `exports/` are separate. The default output root
is `/root/autodl-fs/outputs_ar_joint`. `result/<tag>/joint_ft/status.json` and
`metrics.csv` describe training; `joint_control/` describes preflight and
formal locked evaluation. No other stage or job is launched.
