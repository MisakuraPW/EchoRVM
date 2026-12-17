# JT / JE: one shared stream, two EF adaptations

Run after JO, JO2, JOD and JD have finished. Use the existing AutoDL data and result layout; no source run is modified.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -u tools/run_ar_je.py smoke --tag ar_je_20261217 &&
python -u tools/run_ar_je.py run --tag ar_je_20261217
python tools/plot_ar_je.py /root/autodl-fs/outputs_ar_je/result/ar_je_20261217
```

The smoke path and plan never build a TEST cohort. Repeating run with the same tag checks identity, regenerates RAM caches and resumes each head from its last epoch. Use ckpt/<tag>/{JT,JE}.pt only with the recorded parent and the corresponding readout. The state dict alone does not encode the FIFO rule.

Source is JOD only with exact EF replay, M within +0.05 pp of B1, faster shared inference and lower natural VAL J than JD. Otherwise JD. This is a starting rule, not a revision of the J≤1 acceptance criterion.

TRAIN: one natural and one coherent augmented 0-origin view alternated per patient. Cache only frozen 16×384 descriptors in host RAM. Each active C0 starts from the same parent. TRAIN length ends at the last complete clip through 192, with L1 averaged within patient before averaging across patients. AdamW 1e-5, WD .01, norm 1, batch 32, seed 42, 16 epochs, patience 5. No new SSL or segmentation training.

JT uses ordinary four-slot C0. JE additionally retires the oldest 16 descriptors once at their last positions. The weighted historical mean and log attention mass occupy 260 bytes FP32 plus one counter; division of total old mass by the count prevents attention growing mechanically with history length. No per-window probability averaging. The online implementation is checked against explicit concatenation, including gradients. First prediction equality applies before adaptation only.

Select each arm independently by earliest minimum natural VAL M on 1131 videos: mean absolute error over arrivals 80/96/112/128. Both receive full formal TEST after locks. mean5 is the error of the mean of the first five predictions, not M. Cumulative is the running mean of parent predictions, never using future information. For this reference mean5 is the mean of those running estimates, not the final cumulative prediction. 192 and 256 summaries condition on availability; late refers to 144–192. Per-arrival available counts are not fixed cohorts. Positive paired error differences mean worse for the first system. Prediction bias is predicted minus annotated EF. Only VAL rows leave the server.

Development thresholds: improve M by ≥.03 pp, lose ≤.05 at first read and mean5, ≤.10 / .05 on M below / at least 50 EF and remain faster than two full models. Strong history evidence additionally requires JE to beat JT and the running parent by ≥.03 M with lower 128 and lower 144–192 errors. No claim of improvement on segmentation: its predictions are unchanged, verified by frozen weights and a dense 128-frame mask replay. Timing includes segmentation and synchronization. Persistent bytes are tensor storage, not total process memory.
