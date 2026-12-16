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

## Mutually exclusive B2-balance and B2Q

Use a **separate checkout** after B1. Do not edit the running pipeline.
The plan checks only the B1 FP32 post-lock VAL summary. Run is skipped
unless B1 improves instantaneous MAE (mean per-case absolute error over
reads 2-5) AND first-read MAE is at least 0.05 pp worse than FT21 or the
standard single-window MAE is at least 0.05 pp worse than 3.91349.
The printed choice is B2 for this balance condition. When update MAE
improves but neither cold-start threshold fires, choice is B2Q instead.
If update MAE does not improve, choice is null and neither will run.
Both training commands require completed B1 and compact probe.

```bash
python tools/run_ar_balance.py plan --parent "$TAG" --tag ar_balance_20261217
python tools/run_ar_balance.py smoke --parent "$TAG" --tag ar_balance_20261217
python tools/run_ar_balance.py run --parent "$TAG" --tag ar_balance_20261217
```

For B2Q only, substitute `--arm B2Q --tag ar_query_20261217` for the
balance tag argument. A mismatched arm exits without training. B2Q keeps
the entire B1 data/loss recipe. Project the updated 384-D state after
affine-free layer normalization with a zero-initialized biasless linear
layer. Add its dot product with each segment's normalized pre-position
mean projected descriptor, divided by 8, to that segment's 16 C0 logits
before softmax. There are 24,576 additional parameters and no additional
carried tensors. The same readout is used for all training and scoring.
See attention.json for ordinary continuous trajectory segment statistics.
The following sampling change applies **only to B2-balance**.

Same starting SSL400, not the B1 FT checkpoint. Only TRAIN changes:
with m possible reads, choose a random real W64 with probability
(m-2)/(2(m-1)) for m>=2 and zero for m=1, otherwise use the original
B1 sample. Expected first-read weight p+(1-p)/m equals 0.5 when m>=2.
Short-only cases still contribute 100% first reads. This also changes
first-position exposure and compute, not a pure loss-weight ablation.
See train_cold_weight, observed_clips, train_seconds and visited_windows
in B2/metrics.csv. Selection uses unmodified VAL 128; post-lock VAL/TEST
compare AR/B1/B2 at identical starts, without fitting another reference.

## E1: earlier first estimate

Separate directory after completed B1 and B2Q. The parent is an architecture
and a sealed inference reference, never an FT initialization. Choose Q from
locked VAL only when mean5 or instant2-5 MAE improves by >=0.05 pp and
neither, first or standard single deteriorates by >0.05. Otherwise use B1.

```bash
python tools/run_ar_early.py plan --tag ar_early_20261217
python tools/run_ar_early.py smoke --tag ar_early_20261217
python tools/run_ar_early.py run --tag ar_early_20261217
```

Every patient still contributes one real sequence. For 32/48 use two/three
L16 descriptors with relative positions starting at zero, no padding or
new parameters. TRAIN: 1/8 of each early absolute error + 3/4 of the mean
of mature absolute errors. Select using val_loss = val_selection_score:
1/8 of each early MAE + 3/4 MAE of the mature mean, NOT val_mae_pp alone.
At lock, score full prefix populations separately from 128+ matched cohorts.
Compare to the parent's direct early reads; the predeclared mature cost
threshold is +0.05 pp. Seconds saved in acquisition (32/FPS) do not measure
the time saved by computation. For plotting follow-ups use --arm and
--parent pointing to the verified B1 result directory.
