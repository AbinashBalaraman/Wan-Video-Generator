# WanGen — Wan2.2 A14B video pipeline

Turn a text prompt or a local starting image into a silent MP4 using the official Wan2.2 A14B Diffusers checkpoints. Inspect the plan without a GPU, network connection or credentials. Actual rendering requires a suitable **local** CUDA runtime, available weights, enough CPU RAM/VRAM and FFmpeg; this runner does not provision or purchase cloud compute.

### 1. Plan a job (standard library only)

```sh
python wangen.py --prompt "Wind moving across a lake" --frames 16 --seed 27 --output lake.mp4
python wangen.py --prompt "Clouds pass" --image ./start.png --width 832 --height 480 --output clouds.mp4
```

The default prints JSON and writes no media. The temporal VAE operates on 4k+1 frames; a 16-frame request generates 17 internally and encodes the first 16. Resolution must be divisible by 16. Image inputs must be local files. Output paths must be new.

### 2. Render on approved GPU hardware

Install the correct CUDA build of PyTorch for the host, FFmpeg with a working `libx264` encoder, and `python -m pip install -r requirements.txt`. An official T2V or I2V Diffusers snapshot must already be cached or supplied via `--model-dir` (directory containing `model_index.json`). Downloads are **off by default**. `--allow-download` opts into potentially very large model downloads, not a paid hosted service.

```sh
python wangen.py --prompt "Wind moving across a lake" --frames 16 --output lake.mp4 \
  --model-dir /models/Wan2.2-T2V-A14B-Diffusers --memory model-offload --execute
```

For notebooks, the originally documented import also exists: `from Wan22_Diffusers_T4 import generate_video`. Supply the same settings as keywords (`num_frames`, not `frames`); a successful call returns the new MP4 path.

- `model-offload` moves components between CPU and CUDA; `sequential-offload` uses smaller, slower transfers. `resident` puts the full pipeline on one GPU.
- `dual-balanced` asks Diffusers to place components across visible devices (requires at least two GPUs). It is **not** tensor parallelism, nor a promise that either transformer fits an individual device.
- `--fp8` requests FP8 *storage* for both denoisers with layerwise upcasting for computation. This is not native FP8 compute or a fully FP8 checkpoint; full-precision loading can still require substantial host RAM. This runner refuses to combine it with balanced dispatch.
- Bfloat16 is used only when supported, otherwise float16. The VAE stays in float32. Do not assume a particular T4/P100 fits these models: qualify frame count, resolution and offload on the actual machine.

### Batch/dataset mode

```sh
mkdir -p renders
python wangen.py --batch examples/jobs.jsonl --output renders
# Add --execute only after checking the printed plan.
```

Each nonblank line specifies a `Request`: prompt, optional relative image, dimensions, frames, fps, steps, seed and memory options. The runner validates all jobs before any inference. Each gets a deterministic filename (`wan-0001.mp4`, etc.); a successful render prints a JSON receipt identifying the job and artifact. Each job currently loads its own pipeline, favoring isolation over throughput.

### Existing ComfyUI workflow

```sh
python wangen_comfy.py my-wan-api-workflow.json --node 7 --field text \
  --prompt "A leaf turns in the wind" --output queue-request.json
```

Use an **API-format** export of an already reviewed local Wan workflow. Supply the exact node ID and input name; the planner refuses unknown targets. Without `--submit`, no server is contacted. With `--submit` it enqueues that workflow at a local loopback ComfyUI server (default port 8188) and reports the returned prompt ID. Queue acceptance is not a finished video. No remote tunnel, untrusted graph installation, custom-node installer or separate cloud runtime is started. Stock native Wan torchrun and custom ComfyUI cloud installers are not implemented here.

### Verification

```sh
python -m unittest discover -s tests -v
```

Plan validation and compatibility tests need no GPU. The codec test also needs Pillow, FFmpeg and FFprobe. It injects **synthetic frame output** in place of the diffusion pipeline and then verifies a real silent H.264 MP4, dimensions, frame count and output protection. It does not prove image quality, GPU capacity, FP8/dual-GPU inference or trained-model execution. A full model run and a real ComfyUI completion still require the relevant installed checkpoints and hardware.

**Upstream references:** [official T2V](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers), [official I2V](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers), [Wan Diffusers API](https://huggingface.co/docs/diffusers/api/pipelines/wan), [memory and device placement](https://huggingface.co/docs/diffusers/optimization/memory). Respect the models' license and the rights to any input media.
