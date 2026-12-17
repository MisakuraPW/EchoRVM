# T2: paired temporal margins, no change to encoding

Run after JS1 full completion. Uses the sealed VAL decision and matched
batch-one latency, never TEST to select. JS1 only if J <= 1, output checks
pass (including J replay within 0.02 normalized units), and median 128-frame
latency is less than two models. Otherwise use S0. No extra SSL or EF fit.

```bash
export OMP_NUM_THREADS=2
TAG=ar_t2_20261217
python tools/run_ar_t2.py plan --tag "$TAG"
python -u tools/run_ar_t2.py smoke --tag "$TAG" &&
python -u tools/run_ar_t2.py run --tag "$TAG"
```

Original FP32 backbone, recurrent history, decoder including final norm and
foreground minus background center stay frozen. For zero-based real frame f
supervise the margin m-d at even and m+d at odd positions. The reference
loss is two-class soft Dice using logits [0,margin], averaged within
patient then over patients. No artificial adjacent label. Drop the copied
terminal position. Only the difference projection trains (12352 parameters).
No augmentation. Cache only labelled final-normalization features, masks
and original margins in memory. TRAIN stops at the last supervised clip;
full VAL and post-lock TEST roll to EOS.

AdamW 0.001 WD .01, 128 patients per update except remainder; measure
microbatches, 20 epochs, patience 5. Repeat command for epoch recovery;
cache is intentionally rebuilt. Lock earliest highest VAL patient Dice.
Acceptance is based on VAL only: +0.03 pp patient mean or better, at most
0.03 pp global loss, neither offset nor annotated-area phase loses >0.10 pp.
Repetition rate and predicted area changes are not evidence of correctness
on unannotated frames. Annotated ED/ES use larger/smaller area proxies.

Under outputs_ar_t2, result/TAG is separate from ckpt/TAG. The exported
t2_pixel_exit.pt contains a source SHA and format
ar-t2-interleaved-even-odd-margins-v1. Apply ar_t2.folded to 196x192 norm
outputs instead of the old binary projection. The two planes are times,
not classes: threshold each at >0 independently. Do not use old argmax.
Same decoder calls and deployment weight dimensions. Plot aggregate
metrics and anonymous VAL panel via tools/plot_ar_t2.py RESULT.
