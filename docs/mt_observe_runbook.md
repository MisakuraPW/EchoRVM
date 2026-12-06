# MT-Observe: shared causal cut policy

```bash
python -u tools/run_mt_observe.py plan --tag mt_observe_20261206
python -u tools/run_mt_observe.py smoke --tag mt_observe_20261206
python -u tools/run_mt_observe.py run --tag mt_observe_20261206
```

The only trained model is a shared router, supervised by both tasks from its
first update. It observes one frozen M-SSL state from frames 1-16 and 8 recent
16x16 frames (17-24). At frame 24 it chooses the cuts for frames 17-48:
8+24, 16+16, or 24+8. Every full window covers the same 64 real frames, with
four scorer encoder calls, no odd padding, and a common final 16-frame segment.
Available shorter segmentation windows preserve their final remainder; windows
shorter than 48 real frames use fixed16. All windows reset history independently.
The protocol knows whether the window reaches 48, not future pixel values;
it does not establish latency or behavior on an unbounded live stream.

The router never sees task identity, EF labels, or trace times/locations. The
two locked M task weights remain frozen and each computes its own genuine
history and task output. A shared router plus a separate SSL prefix and two
task models is not a joint multi-task backbone. Formal inference uses only
the selected route for each task. Multi-route extraction is offline training
and development, and shared-prefix time is measured separately from scorer time.

TRAIN draws bounded patient panels independently by task. EF uses legal dense
single W64; split-specific dense windows and real causal short segmentation
windows reuse the coverage rules. EF windows containing a real annotated frame
may add segmentation supervision without using the annotation to select those
EF windows. There is no augmentation in the router's frozen cost bank: all
candidate paths and labels see the same native pixels. Missing and causally
unaffected labels contribute no cost for that task. Training minimizes the
expected per-route cost (EF absolute error or calibrated segmentation soft Dice
loss), not the loss of a mixture of task predictions. Task weights are equal;
scales are mean absolute candidate-minus-fixed cost measured on TRAIN with
small predetermined floors. For a mixed window, multiple traces are averaged.

Before extraction, a fixed real GPU panel tunes microbatch/workers, measures
single-path/shared-prefix cost, and caps the TRAIN panel by throughput. DATA
sample budgets never come from task scores. The router trains at most 24 fixed
epochs and selects the earliest maximum of equal standardized VAL improvement
over fixed16 (single-window EF MAE and patient Dice). Smoke uses a truncated
TRAIN/VAL-only panel with separate output; TEST labels only open after the
formal router lock. Evaluation reports native/fixed16/cross-patient length-
matched permutation/state-only swap, patient pairs, EF single/five and full
segmentation coverage, including short fallback. The policy controls never
replace genuine scorer memory. Permutation leaves impossible donor matches
unchanged and never shifts the route distribution. The VAL oracle uses labels
to describe headroom and conflict; it is not deployable or used in routing.

Verified checkpoints, JSON/CSV/ZIP results, and resumable tensor/compact-row
caches are separate under `ckpt`, `result`, and `cache`. Resume the same command
and tag. Use `result/<tag>/status.json`, `router_metrics.csv`, and the launch
log to inspect progress. No reuse of J-EF weights, new SSL, or scorer updates.
