# CRMAE development figure atlas

This is an internal exploratory atlas, not the final manuscript artwork. It
never requires training, downloading, reading TEST results, or changing cloud
workloads. Run from the MAE checkout. Use archived locked files, not a new head.

```powershell
python -u tools/crmae_figure_atlas.py --periodicity-cases 128
python -u tools/crmae_atlas_probe.py --device cpu --threads 6 --history-cases 6 --extra-per-h 1
# Optional with SimpleITK and a pre-existing local TED batch:
python -u tools/crmae_atlas_ted.py
python -u tools/crmae_figure_atlas.py --reuse-periodicity
```

The first command creates a provisional atlas plus three deterministic VAL
sample IDs for the local dense segmentation probe. The second command uses
archived A-R EF epoch 21 and segmentation epoch 48, each checked against its
SHA256; their original distinct task heads/backbones are not mixed. It saves
small intermediate JSON files, rewriting the history file atomically after
each completed patient. The final command integrates the probes in the gallery.
Use the same `--output` on all invoked entry points for another tree. On AutoDL use
`--device cuda --data /path/to/EchoNet-Dynamic --weights /path/to/A-R-weights`;
include original VAL archives in the documented relative `outputs/` locations
and the decoded-frame inventory in the dataset. No CUDA work is queued by the
local workflow. CPU timing is supported and must stay labeled CPU.

## Source and interpretation

- P01/P02 reuse the November development atlas, which includes CAMUS half-cycle
  geometry and EchoNet endpoints. They do not yield complete-cycle truth.
  TED is a separate optional P01b/P02b stream restricted to the first 25
  local candidates. Both end images must match official CAMUS TRAIN/VAL with
  score >= .995 and margin >= .005 before any TED mask is opened. Failed
  matches do not lower the threshold. TED is one cycle, not beat-wise truth;
  the dense reference includes interpolation/review between manual anchors.
- P03/P05 use native AVI, the local frame-count inventory, and original split
  metadata. The frequency-selected appearance recurrence proxy cannot count
  physiological beats as ground truth. P04 uses A-R segmentation area from a
  continuous real cine and archived *independent* W64 area predictions. It
  does not stitch overlapping windows, and uses one point per native tubelet.
- P06 uses archived E0 VAL single and up-to-five predictions from the same
  source cases. At equal window count, the middle start is shared and the
  closest/farthest distinct starts are chosen without targets. Cumulative
  curves use the fixed five-distinct-window population, a center first window
  then greedy source union coverage. Reported windows are separate forwards,
  not independent patients and not a recurrent stream.
- P07/P11/P12 separate structural interaction accounting and capability from
  empirical performance. P08 is measured local A-R FP32 and a separate legacy
  B0 VAL audit, not a fair architecture ranking. P08b uses the same spatial
  weights for operator replay, including a one-frame surrogate, not trained
  VideoMAE or historical RVM. Decode, task heads and arrival wait are excluded.
- P09 uses original E0 single starts, the same source W64 and target, H0 and
  legal real H16/H32/H64/H128, plus same-length repeated-prefix controls at
  H32/H64/H128. Recurrence follows a single trajectory and the last W64 FIFO
  is asserted. Report both availability and matched sample sizes; thresholding
  the central image gradient is only a quality proxy. P10 keeps the separate
  October fixed-head results and December joint-reader swap results distinct.

## SegRWMA and other datasets

The default SegRWMA pass audits only 2D A4C image headers and whether label
files exist. Do not infer phase from regional wall area or from ordering alone.
For a real local phase audit, supply `--segrwma-development-csv` whose header is
`case,split,ed1,mid1,es1,ed2,mid2,es2`. The six indices must be verified
zero-based phase metadata, and all rows must have known TRAIN/VAL membership.
The reader checks the six nonempty indices exactly against the sparse labels;
missing or disagreeing records are disclosed. The resulting foreground geometry
is a wall measurement, not cavity area, volume, or EF. No CardiacNet phase
panel or matched cross-architecture task/cost frontier is claimed.

Open `outputs/crmae_figure_atlas_v1/index.html`. The companion figure index,
per-case pseudonymous CSVs and probe metadata preserve the denominators and
source conditions; raw identifiers and original videos are not exported.

## TED original-grid recheck (P01b/P02b)

```powershell
python -u tools/crmae_atlas_ted_grid_audit.py
```

This separate image-only audit writes `probe_ted_native_grid.json` and never
overwrites the first `probe_ted.json`. It uses local original CAMUS TRAIN
images under `training/` whose IDs are in the disjoint development lists. It
validates both ED/ES NIfTI images against the originals: when native y spacing
is half x spacing, it samples rows `0,2,...` on the same physical grid and
requires both resulting images to be byte-exact and uniquely paired. Folder
name equality is not evidence. It applies the same fixed spatial sampling to
TED, retaining the original 48x48 two-endpoint score >= .995 and uniqueness
margin >= .005 against all 450 CAMUS development pairs. A finalist would
also need the verified original mapping, the same native grid, and both
unresized endpoint similarities >= .995. The audit opens no masks.

The December 15 recheck verified 400 original CAMUS MHD to development NIfTI
pairings; 374 have different folder numbers. For TED candidates 1-25, 23 had
verified counterparts on the same native grid and still fell below the score
gate. The best common-grid two-endpoint score was 0.99284 (0.99264 before
physical alignment), and the best minimum of the two native-resolution
scores was 0.99345. None of the 23 was exactly equal at both endpoints. The
remaining two had no verified original mapping. No TED case was eligible;
P01b/P02b remain blocked. The thresholds and candidate list were unchanged,
and other atlas figures were not regenerated.
