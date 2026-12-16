# A-R400 rolling EF (A / B1)

Use the same filesystem mount and archived manifest, Stage A and E0 runs as
`tools/run_ar_motion_ft.py`. The commands below run **serially** in the project
root, using the echocardmae environment. Check GPU occupancy before starting.
Use a fresh tag for different code; repeat an unchanged command to resume.

```bash
export OMP_NUM_THREADS=2
TAG=ar_rolling_20261217
python -u tools/run_ar_rolling.py --tag "$TAG" --smoke
python -u tools/run_ar_rolling.py --tag "$TAG"
python -u tools/run_ar_rolling_ft.py smoke --tag "$TAG"
python -u tools/run_ar_rolling_ft.py run --tag "$TAG"
python -u tools/probe_ar_compact_cache.py --tag "$TAG"
```

No D, ablation, segmentation or SSL training is queued. The optional
`--include-deployment-reference` is only for a separate deployment study.
A uses the VAL-locked A-R FT21. Each 16-frame clip has the original local
positions; each read uses the most recent four descriptors (16 rows per
clip) indexed 0..63 by C0. Window reset means the original recursive W64
forward at the same end, not a non-recurrent model. Continuous mode starts
at 0 with empty state and retains S as the FIFO slides. The primary cohort
has at least 128 real frames; 192/256 describe nested, different populations.
Latency: warmed FP32, batch 1, CUDA sync, excluding image I/O; A repeats
one resident cine, not 12 independent patients. Tensor payload excludes
model and temporary workspace. The compact probe separately tests 32 VAL
cines, keeps the projected tubelets before positional encoding and carries
the original S. This changes neither task weights nor total VRAM claims.

B1 uses A-R SSL400, not an existing supervised FT, and one real span per
eligible TRAIN case per epoch (longest multiple of 16 up to 128, randomized
start, shared augmentation). Mean absolute EF error in pp over reads then
over cases; gradients through S and the four-clip FIFO. Same head and AdamW
recipe, 32-epoch cap, patience 8, effective batch 32; BF16 epoch selection
by smallest full eligible VAL MAE of the five-read mean (earliest tie).
Runtime search changes micro-batch, checkpointing, CPU and workers only.
Smoke checks use TRAIN updates that are discarded. For B1 the inherited
spatial recipe's max_window_frames=64 refers to the **readout** only.
The full inherited VAL id list is the split exclusion set, not the rolling
denominator. The SSL exposure is transductive; FT uses TRAIN only.

Results: `/root/autodl-fs/outputs_ar_rolling/result/$TAG`; weights under
`ckpt/$TAG` in the same root. Check B1/status.json, metrics.csv and
rolling/TEST_LOCK.json. Formal evaluation runs after VAL lock for B1 and
FT21 in FP32. It replays E0 starts for whole-population standard single
and uniform multi-window EF, separately from rolling. The comparison CSVs
use patient-paired percentile bootstrap (5000, seed 20261215), left minus
right. Instant 2..5 averages absolute errors; mean5 takes the absolute
error after averaging predictions. SD uses divisor 5, cancellation is mean
absolute error minus absolute mean error. Bias is predicted minus observed.
All interval estimates are descriptive, especially small long-video strata.

For local plots copy A/AR plus B1/metrics.csv only; run
`python tools/plot_ar_rolling.py <local-result-directory>`.
No TEST labels are needed for plotting. Keep checkpoints, clinical data
and per-case records out of Git.
