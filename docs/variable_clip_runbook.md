# A-R Variable Clip Feasibility

This runner extends the independent 400-epoch A-R checkpoint, not the old
four-segment Stage B observer. It does not launch a new 400-epoch run, train a
stop/continue observer, add motion supervision, or modify the old checkpoints
and evaluation outputs.

## Run

From the repository root with the project Python environment active:

```bash
python -m pytest tests/test_variable_clip.py -q

python tools/run_variable_clip.py plan --tag variable_clip_20261204
python -u tools/run_variable_clip.py smoke --tag variable_clip_20261204
python -u tools/run_variable_clip.py run --tag variable_clip_20261204
```

The local pytest command uses a small file-backed fixture and real CPU model
updates; it does not need EchoNet-Dynamic or access TEST labels. The cloud smoke
uses the configured real A-R source and short TRAIN/VAL budgets, and gets its own
`_smoke` tag. `plan` checks inputs but starts no training. `run` is the paid
formal queue and should only be started once the GPU is reserved for this project.
It runs only `M_ssl`, `M_ef` and `M_seg`. Use a new tag if the tag was used with
the old F/M/A/J queue.

The default source is the sealed `patch8_stage_a_v1_AR` run under
`/root/autodl-fs/outputs_cr_stage_a`. Keep its original absolute request,
TRAIN/VAL coverage and unlabeled SSL inventories accessible. The runner verifies
the exact A-R SSL400 checkpoint SHA256, not just its filename. Override
`--source-root`, `--source-tag`, `--data-root` and `--root` for the corresponding
existing layouts; a relocated checkpoint without the recorded input layout is
not interchangeable. Historical task weights are not required: old task
requests and sealed summaries supply the recipe and VAL lock. SSL exposure
remains transductive and unlabeled across
splits. TEST labels are not used for fitting, policy training, or length selection.

P0 exercises the longest allowed segment (default 64) through the actual
encoder, SSL decoder and full task heads with a backward pass, BF16 and
checkpointing on CUDA. On verified OOM, retry a **new** tag with a smaller locked
`--length-cap` (at least 16). It does not silently narrow length support. P0 is a
batch-one stress check, not an ETA; the production runner separately tunes real
micro-batch, workers and recomputation by throughput, and tests long segments
for variable learners before timing their ordinary draws. No CUDA throughput is
inferred from the CPU smoke.

## Protocol

| Phase | Work |
| --- | --- |
| M-SSL | 40 additional epochs from A-R SSL400, batch 64, LR 2e-5, two warmup epochs, no augmentation or early stopping. Keep 0/10/20/40 and resumable state. Epoch 40 is the first assessment point, not evidence of sufficient adaptation. |
| M-EF / M-seg | Independent full fine-tunes from M-SSL. Both train with content-independent q (25% fixed L16, otherwise random cuts). Original task optimizer, LR, loss, and VAL patience; full annotated segmentation VAL rather than the old selection subset. Select under fixed L16. |

There is no F, F+, M+, A or J training in the default queue. `--ft-epochs N`
sets a maximum (default 100), not a forced duration: the original VAL patience
can stop each fine-tune independently. M uses variable clips but does not learn
which boundaries to choose.

Every real window starts fresh. Odd clips duplicate their last frame only for
tubelet embedding. Reconstruction targets stay defined on a fixed source grid;
the copy has no loss contribution, cache slot or output time index. SSL state
pooling weights each visible tubelet by its actual number of real frames.
Exact-length buckets avoid all-invalid temporal attention rows. The cache holds
at most 64 real positions, using spatially pooled descriptors for EF and only
target-specific spatial grids for segmentation. Segmentation retains repaired
ED/ES coverage, but artificial left copies in recovered windows are removed in
**all** new arms. The grouping is causal at decisions under a known window
horizon; inference within each collected clip is still bidirectional. No claim
of arbitrary-horizon capture or zero-latency frame-level segmentation is made.

## Optional learned policy

This explicit opt-in starts training. It requires an already completed M run
with the same tag and output directory:

```bash
python -u tools/run_variable_clip.py policy --tag variable_clip_20261204
```

The `_policy` result and checkpoint tag is separate. A freezes the final M
learner for two actor epochs. J continues from A with the M learner's exact
final AdamW moments, even when M ended by early stopping: 20 learner epochs
and five alternating actor epochs per task. Learner routes are mixed at
50/25/25 sample/argmax/q; the last two learner epochs are argmax only.
The same-weight VAL audit compares argmax to permuted cuts and a fixed length
selected on separate development patients. Without a matched continuation
control, J's additional training cannot be attributed solely to learned cuts.

The actor sees the arrived segment-start frame, previous frame, detached old S
and time/remaining-length scalars, not target identities. It folds tail actions
before both sampling and argmax. Self-critical sampled and greedy paths each
run their own S/cache. Segmentation uses one task label per dataset record; only
the actions up to its supplying clip receive its advantage. EF credits the full
trajectory. The weighted prefix-credit helper is tested for multiple targets.

## Outputs and decisions

`result/<tag>` contains stage status, locked protocols, timings, curves, patient
and per-window records. `ckpt/<tag>` contains weights and durable epoch-boundary
resume state, including actor optimizer state in J. The same command and tag
resume a failed stage without retraining verified completed stages. A partial
epoch, including its actor block, is replayed from the last complete boundary.

The formal M runner locks both chosen task checkpoints and both inference
protocols before opening applicable TEST labels. On full VAL and TEST it runs
each checkpoint twice: fixed L16 (4x16 on ordinary W64), and predeclared,
deterministically seeded variable q. It reports EF single-window and separate
up-to-five-distinct-uniform-W64 metrics, and segmentation patient/global Dice.
The two M readouts share weights, frames, labels and window positions. Short
rescued windows retain the same annotated targets as A-R but use only real
observed frames. `result/<tag>/variable_clip_control/comparison.{json,csv}`
checks paired observations and reports variable-minus-fixed patient differences.

Historical A-R400 references use existing `e0_val` / `e0_test` EF archives under
`--baseline-ef` and full segmentation VAL/TEST archives in `--source-root`.
Neither baseline task checkpoint is opened. The summary checks archived weight
hashes and EF/window or segmentation target keys before reporting descriptive
differences. Missing archives or mismatched populations are labeled, not
silently replaced. The A-R comparison is not a controlled estimate of variable
SSL: extra training, checkpoint selection, and treatment of short boundary
windows can differ.

The result-only exports are `<tag>.zip`, `<tag>_val_full.zip` and
`<tag>_test.zip`. Primary evaluations and `partition_random/` are stored
separately inside the corresponding evaluation directories.

## J-EF: one learned-cut follow-up

This separate entry uses the sealed M-EF **VAL-best epoch 19** (SHA256 pinned
in code). It never launches SSL, segmentation, or the two-task `policy` queue.

```bash
python -u tools/run_variable_clip_ef_policy.py plan --tag variable_clip_j_ef_20261206
python -u tools/run_variable_clip_ef_policy.py smoke --tag variable_clip_j_ef_20261206
python -u tools/run_variable_clip_ef_policy.py run --tag variable_clip_j_ef_20261206
```

The smoke uses a separate `_smoke` tag, runs both phases on a small TRAIN/VAL
slice and never opens TEST labels. The formal run replays fixed16 from the
parent on a fixed TRAIN/VAL panel, tunes execution parameters on the real GPU,
and has two actor warm-up epochs followed by 12 learner epochs. A predeclared
lower-budget run can use `--joint-epochs 8` before training starts. A is an
initialization phase of J, not an independent comparison candidate. The
learner starts fresh AdamW at `1e-5`, not the M epoch-29 optimizer; only the
new actor state carries from warm-up. Learner batch is 32, actor batch is 16.
An actor pass precedes epochs 1, 5, and 9 (1 and 5 for the 8-epoch plan).
The last two learner epochs use argmax instead of the 50/25/25 mixture.
Resume the same version, command and tag from durable epoch boundaries.

Every J epoch is eligible for selection by full VAL native single-window MAE
(strict improvement, earliest on ties). The locked J receives full native,
fixed16 and whole-path-permuted single-window VAL and TEST evaluations on the
same source frames, plus native five-window VAL and TEST. The permutation
uses native cuts from other windows, not labels, and preserves the cut
distribution. `learned_cut_comparison/comparison.json` records path diversity,
paired MAE, and the historical baseline. A gain over M alone does not identify
the effect of the cut policy. Archives are separate from checkpoints.
