# WanGen — AI Video Generation Pipeline

GPU-optimized pipeline scripts for running Wan2.2 text-to-video and image-to-video AI models on cloud GPU platforms (Google Colab / Kaggle).

## Features

- **14B Parameter Models**: Run Wan2.2 large-scale video generation models
- **FP8 Quantization**: Reduced memory usage for running on consumer GPUs
- **Dual-GPU Support**: Distribute inference across multiple GPUs
- **ComfyUI Integration**: Visual workflow pipelines for video generation
- **Dataset Creator**: Tools for generating training data from text/image prompts
- **Multiple Backends**: Diffusers, ComfyUI, and native HuggingFace inference

## Scripts

| Script | Description | Platform |
|--------|-------------|----------|
| `Wan22_14B_Runner.py` | Main 14B model runner | Kaggle/Colab |
| `Wan22_FP8_Runner.py` | FP8 quantized inference | Kaggle (T4/P100) |
| `Wan22_Diffusers_T4.py` | Diffusers pipeline for T4 | Colab (T4) |
| `Wan22_DualGPU_Generator.py` | Dual-GPU distributed generation | Multi-GPU |
| `Wan22_14B_DatasetCreator.py` | Generate training datasets | Kaggle/Colab |
| `ComfyUI_Wan2_2_Colab_Optimized.py` | ComfyUI workflow setup | Colab |
| `ComfyUI_Wan2_2_Kaggle_Robust.py` | Robust Kaggle ComfyUI runner | Kaggle |
| `Wan22_Native_HF.py` | Native HuggingFace pipeline | Any GPU |

## Quick Start

```python
# On Google Colab
!pip install diffusers transformers accelerate
from Wan22_Diffusers_T4 import generate_video

video = generate_video(
    prompt="A futuristic city at sunset",
    num_frames=16,
    height=480,
    width=832
)
```

## Requirements

- Python 3.10+
- PyTorch 2.0+
- CUDA-compatible GPU (16GB+ VRAM recommended)
- diffusers, transformers, accelerate

## Tech Stack

Python · PyTorch · Diffusers · HuggingFace · ComfyUI · Google Colab · Kaggle

## License

MIT
