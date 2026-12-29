"""Wan2.2 A14B local Diffusers runner. Planning needs only Python's standard library."""
from __future__ import annotations
import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
import sys
import tempfile

MODELS = {"t2v": "Wan-AI/Wan2.2-T2V-A14B-Diffusers", "i2v": "Wan-AI/Wan2.2-I2V-A14B-Diffusers"}
MEMORY = ("model-offload", "sequential-offload", "dual-balanced", "resident")


@dataclass(frozen=True)
class Request:
    prompt: str
    image: str | None = None
    width: int = 832
    height: int = 480
    num_frames: int = 17
    steps: int = 40
    fps: int = 16
    seed: int = 0
    memory: str = "model-offload"
    fp8: bool = False

    def plan(self, model_dir=None):
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("Provide a nonempty prompt.")
        for name in ("width","height","num_frames","steps","fps","seed"):
            if type(getattr(self,name)) is not int:
                raise ValueError(f"{name} must be an integer.")
        if min(self.width,self.height) < 16 or self.width%16 or self.height%16:
            raise ValueError("Width and height must be positive multiples of 16.")
        if min(self.num_frames,self.steps,self.fps) < 1 or not 0 <= self.seed < 2**63:
            raise ValueError("Frames, steps and fps must be positive; seed must fit a positive signed int64.")
        if self.memory not in MEMORY:
            raise ValueError("Unknown memory mode.")
        if type(self.fp8) is not bool:
            raise ValueError("fp8 must be a boolean.")
        if self.fp8 and self.memory=="dual-balanced":
            raise ValueError("FP8 casting with balanced dispatch is unverified; choose one.")
        if self.image is not None and not Path(self.image).is_file():
            raise ValueError("I2V requires an existing local image file.")
        mode = "i2v" if self.image else "t2v"
        model = MODELS[mode]
        if model_dir:
            model = str(Path(model_dir).resolve())
            if not (Path(model)/"model_index.json").is_file():
                raise ValueError("The local model directory must contain a Diffusers model_index.json.")
        # The temporal VAE takes 4k+1 frames; trim the synthesized frames to the request.
        return {**asdict(self), "mode":mode, "model":model, "pipeline_frames":1+4*math.ceil((self.num_frames-1)/4),
                "minimum_cuda_devices":2 if self.memory=="dual-balanced" else 1}


def save_mp4(frames, output, fps):
    """Encode silent H.264 from PIL frames; publish only a complete, new file."""
    output=Path(output)
    if not frames or fps < 1 or not output.parent.is_dir() or output.suffix.lower()!=".mp4":
        raise ValueError("Expected frames, positive fps and an MP4 path in an existing directory.")
    if output.exists(): raise FileExistsError("Output exists; choose a fresh path.")
    if not shutil.which("ffmpeg"): raise RuntimeError("Install FFmpeg with the libx264 encoder.")
    w,h=frames[0].size
    if w%2 or h%2:raise ValueError("MP4 dimensions must be even.")
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging=Path(temp)/"video.mp4"
        command=["ffmpeg","-nostdin","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s:v",f"{w}x{h}",
                 "-framerate",str(fps),"-i","pipe:0","-an","-c:v","libx264","-pix_fmt","yuv420p",
                 "-movflags","+faststart",str(staging)]
        with subprocess.Popen(command,stdin=subprocess.PIPE) as encoder:
            try:
                for frame in frames:
                    if frame.size!=(w,h): raise ValueError("All returned frames must have the same dimensions.")
                    encoder.stdin.write(frame.convert("RGB").tobytes())
            finally:
                encoder.stdin.close()
            if encoder.wait():raise RuntimeError("FFmpeg could not encode the MP4.")
        if not staging.is_file() or not staging.stat().st_size:raise RuntimeError("Empty MP4 export.")
        os.link(staging,output)
    return output


def run(req: Request, *, output, model_dir=None, allow_download=False):
    plan = req.plan(model_dir)
    output = Path(output)
    if output.suffix.lower() != ".mp4" or not output.parent.is_dir():
        raise ValueError("Output must be an MP4 in an existing directory.")
    if output.exists():
        raise FileExistsError("Output already exists. Choose a fresh path.")
    if not shutil.which('ffmpeg'): raise RuntimeError('Install FFmpeg with the libx264 encoder before loading model weights.')
    import torch
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanPipeline
    if not torch.cuda.is_available() or torch.cuda.device_count() < plan["minimum_cuda_devices"]:
        raise RuntimeError(f'{req.memory} needs {plan["minimum_cuda_devices"]} visible CUDA device(s); nothing was generated.')
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    load = dict(local_files_only=not allow_download, use_safetensors=True)
    vae = AutoencoderKLWan.from_pretrained(plan["model"], subfolder="vae", torch_dtype=torch.float32, **load)
    klass = WanImageToVideoPipeline if req.image else WanPipeline
    dispatch = {"device_map":"balanced"} if req.memory=="dual-balanced" else {}
    pipeline = klass.from_pretrained(plan["model"], torch_dtype=dtype, vae=vae, **load, **dispatch)
    if req.fp8:
        storage = getattr(torch,"float8_e4m3fn",None)
        if storage is None:
            raise RuntimeError("This PyTorch build lacks the requested FP8 storage dtype.")
        if req.memory=="dual-balanced":
            raise ValueError("FP8 layer casting combined with device-map dispatch is not supported by this runner.")
        for part in ("transformer","transformer_2"):
            component=getattr(pipeline,part,None)
            if component is None or not hasattr(component,"enable_layerwise_casting"):
                raise RuntimeError(f"The checkpoint cannot use Wan2.2 layerwise FP8 on {part}.")
            component.enable_layerwise_casting(storage_dtype=storage, compute_dtype=dtype)
    if req.memory=="model-offload": pipeline.enable_model_cpu_offload()
    elif req.memory=="sequential-offload": pipeline.enable_sequential_cpu_offload()
    elif req.memory=="resident": pipeline.to("cuda")
    pipeline.vae.enable_tiling()
    kwargs=dict(prompt=req.prompt.strip(), width=req.width, height=req.height, num_frames=plan["pipeline_frames"],
                num_inference_steps=req.steps, generator=torch.Generator(device="cpu").manual_seed(req.seed),
                output_type="pil")
    if req.image:
        from PIL import Image
        with Image.open(req.image) as image: kwargs["image"]=image.convert("RGB")
    frames=pipeline(**kwargs).frames[0]
    if len(frames)<req.num_frames:
        raise RuntimeError("Pipeline returned fewer frames than requested.")
    return save_mp4(frames[:req.num_frames],output,req.fps)


def generate_video(prompt, *, image=None, width=832, height=480, num_frames=17, steps=40, fps=16,
                   seed=0, memory="model-offload", fp8=False, output="wan.mp4", model_dir=None, allow_download=False):
    return run(Request(prompt,image,width,height,num_frames,steps,fps,seed,memory,fp8),
               output=output,model_dir=model_dir,allow_download=allow_download)


def batch_requests(manifest):
    manifest=Path(manifest)
    entries=[]
    for number,line in enumerate(manifest.read_text(encoding="utf-8").splitlines(),1):
        if not line.strip():continue
        try:
            data=json.loads(line)
            if not isinstance(data,dict):raise ValueError("expected a JSON object")
            if data.get("image"):
                p=Path(data["image"])
                data["image"]=str((manifest.parent/p).resolve())
            req=Request(**data); req.plan()
        except (ValueError,TypeError) as error:
            raise ValueError(f"Invalid manifest line {number}: {error}") from error
        entries.append(req)
    if not entries:raise ValueError("Manifest is empty.")
    return entries


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    src=p.add_mutually_exclusive_group(required=True);src.add_argument("--prompt");src.add_argument("--batch", metavar="JOBS.jsonl")
    p.add_argument("--image");p.add_argument("--width",type=int,default=832);p.add_argument("--height",type=int,default=480)
    p.add_argument("--frames",type=int,default=17);p.add_argument("--steps",type=int,default=40)
    p.add_argument("--fps",type=int,default=16);p.add_argument("--seed",type=int,default=0)
    p.add_argument("--memory",choices=MEMORY,default="model-offload");p.add_argument("--fp8",action="store_true")
    p.add_argument("--model-dir");p.add_argument("--allow-download",action="store_true",help="Allow Diffusers to download public model weights.")
    p.add_argument("--output",default="wan.mp4", help="Single MP4 output. With --batch, an existing output directory.")
    p.add_argument("--execute",action="store_true",help="Actually load weights and render. Default: validate and print the plan only.")
    a=p.parse_args(argv)
    try:
        if a.batch:
            if a.image or a.fp8 or any(getattr(a,k)!=p.get_default(k) for k in ("width","height","frames","steps","fps","seed","memory")):
                raise ValueError("Set per-job render options inside the batch JSONL.")
            if not Path(a.output).is_dir(): raise ValueError("--batch requires --output to name an existing directory.")
            jobs=[(req,Path(a.output)/f"wan-{i:04d}.mp4") for i,req in enumerate(batch_requests(a.batch),1)]
        else:
            jobs=[(Request(a.prompt,a.image,a.width,a.height,a.frames,a.steps,a.fps,a.seed,a.memory,a.fp8),Path(a.output))]
        plans=[]
        for req,out in jobs:
            plan=req.plan(a.model_dir)
            if req.fp8 and req.memory=="dual-balanced":raise ValueError("Use either FP8 storage or dual-balanced dispatch, not both.")
            if out.exists() or out.suffix.lower()!=".mp4" or not out.parent.is_dir():
                raise ValueError(f"Expected a new .mp4 path in an existing directory: {out}")
            plans.append({**plan,"output":str(out),"allow_download":a.allow_download})
        if not a.execute:
            print(json.dumps({"status":"plan-only","jobs":plans},indent=2));return 0
        for (req,out),plan in zip(jobs,plans):
            run(req,output=out,model_dir=a.model_dir,allow_download=a.allow_download)
            print(json.dumps({"status":"rendered","job":plan}),flush=True)
    except (ValueError,OSError,RuntimeError,ImportError) as error:
        print(f"WanGen: {error}",file=sys.stderr);return 2
    return 0

if __name__=="__main__": raise SystemExit(main())
