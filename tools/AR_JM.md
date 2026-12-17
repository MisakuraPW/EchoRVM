# JM: frozen JE and JF, one stream

Requires the locked JOD base, JE C0, JF correction, JC VAL audit and a completed JV queue boundary. JV/JA weights are **not** included. Run smoke then run with the same tag (separate result directories):

```bash
python -u tools/run_ar_jm.py smoke --tag ar_jm_20261218
python -u tools/run_ar_jm.py run --tag ar_jm_20261218
```

The sole bundle is /root/autodl-fs/outputs_ar_jm/ckpt/ar_jm_20261218/JM.pt. Requires this repository and its existing PyTorch environment (exact interpreter, torch and CUDA recorded in protocol.json); no data manifest, SSL checkpoint, optimizer, or per-patient features are required by the loader. Verify SHA256 against the result protocol before use. For FP32 reproducibility disable TF32. EchoNet-Dynamic native 112x112 grayscale intensities in [0,1], channel repeated three times. Video tensor B,T,3,112,112, real consecutive frames, no stride. Normalization is internal to the backbone.

```python
import torch
from research_pipeline.ar_jm import load, Live

torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
net = load('/root/autodl-fs/outputs_ar_jm/ckpt/ar_jm_20261218/JM.pt', 'cuda')
stream = Live(net)
for video in videos:  # each video here is one [1,T,3,112,112] CUDA float32 tensor
    stream.reset()
    for x in video.split(16, dim=1):
        masks, ef_pp = stream.push(x) if x.size(1) == 16 else stream.flush(x)
        # masks is [B,T,112,112] bool. ef_pp is [B] or None.
```

Use fixed batch membership per live stream. First EF arrives at 64, then every 16 real frames. Flush only a final partial clip: replicate the last image to run the segmenter but discard padded output and emit no EF. No cross-patient persistence. The cumulative mean of EF predictions is a separately reported average, not the instantaneous output. Projected JE storage counts only live patient tensors, not input, model weights, position constants, peak memory or outputs. Timing measures synchronized GPU processing including dense contour emission, not acquisition/IO. The JE timing row bypasses correction with the refiner resident. In VAL, compare every EF and labeled overlap/pixel count against the archived parents; count agreement does not prove pixelwise equality. A separate TRAIN 256-frame mirror checks all pixels. Formal TEST aggregates only after lock. This is deployment integration, not new training.
