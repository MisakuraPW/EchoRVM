# A-R Variable Clip P0-P4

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

The default source is the sealed `patch8_stage_a_v1_AR` run under
`/root/autodl-fs/outputs_cr_stage_a`. Keep its original absolute request,
TRAIN/VAL coverage and unlabeled SSL inventories accessible. The runner verifies
the exact A-R SSL400 checkpoint SHA256, not just its filename. Override
`--source-root`, `--source-tag`, `--data-root` and `--root` for the corresponding
existing layouts; a relocated checkpoint without the recorded input layout is
not interchangeable. SSL exposure remains transductive and unlabeled across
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
| P1 | F-SSL and M-SSL, 40 matched epochs, batch 64, LR 2e-5, two warmup epochs, no augmentation or early stopping. Pin 0/10/20/40. Use the epoch-40 endpoint, not reconstruction-selected weights. |
| P2 | Separate EF and segmentation F/M fine-tunes; batch 32 and original task LRs/heads/losses. F uses L16, M uses content-independent random partitions with 25% fixed L16. Identical window schedules, full predefined segmentation VAL, common A-R SSL400 initialization of the segmentation head. |
| P3 | Start from the completed M learner, freeze it and train the segment-start actor for two epochs. Evaluate A using its VAL-selected policy and greedy decoding. |
| P4 | F+/M+/J each add 20 learner epochs. J adds five actor epochs, with 1 actor epoch then 4 learner epochs per cycle. Learner routes are sampled/greedy/random at 50/25/25, and greedy-only in the final two learner epochs. |

P2 uses a common predeclared update budget rather than independent patience
stopping: default 100 epochs, or choose `--ft-epochs N` **before starting a new
run** for a smaller matched development budget. VAL still selects deployed P2
weights. P4 starts from the same progress, not different best epochs; M+/J fork
the same M weights and AdamW moments. All three continuation curves use the
same task recipe and VAL selection over the final two learner epochs. A/J
inference checkpoints do not include an ensemble. J's extra policy cost is not
counted as matched learner compute.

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

The VAL audit evaluates same-weight native, length-grouped permuted whole
paths, L16 and a fixed length `8/16/32/64` chosen on separate development
patients. It records donors, actual paths, sample-vs-argmax and argmax-vs-L16
change rates, actual reads/padding and batch-one wall time. A singleton length
stratum necessarily keeps its own path. Native M uses deterministic random
cuts for this audit; primary M/M+ uses L16. A comparison of conditional paths
is not another training arm or permission to tune on TEST.

The formal runner locks all 12 downstream VAL-selected checkpoints before
opening applicable TEST labels. It reports EF single-window and a separate
up-to-five-distinct-uniform-W64 table, and segmentation patient/global Dice.
`result/<tag>/variable_clip_control/comparison.{json,csv}` checks paired source
frames and reports paired patient differences against the fixed control.
`exports/<tag>.zip` and `exports/<tag>_test.zip` contain results only. Formal
reports do not choose or promote an arm on TEST. Historical F0 is an anchor,
not a matched row under the new full segmentation VAL and boundary protocol.
