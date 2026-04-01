# WanGen — AI Video Generation Pipeline

## Overview
WanGen is a highly optimized, GPU-accelerated pipeline designed for the execution of Wan2.2 text-to-video and image-to-video diffusion models. Engineered for deployment across cloud GPU infrastructures (such as Google Colab and Kaggle), it specifically implements FP8 quantization to facilitate the operation of 14-Billion parameter architectures within consumer-grade VRAM constraints.

## Architecture & Technology Stack
*   **Modeling Engine**: PyTorch, Diffusers, HuggingFace
*   **Workflow Integration**: ComfyUI
*   **Hardware Target**: Nvidia T4, P100, Dual-GPU environments
*   **Optimization**: FP8 memory quantization

## Core Features
*   **Large-Scale Inference**: Capable of executing the full 14B parameter Wan2.2 models for high-fidelity video generation.
*   **Memory Optimization**: Utilizes strict FP8 quantization techniques reducing overhead significantly.
*   **Distributed Architecture**: Dual-GPU support routing workloads across asynchronous multi-GPU layers.
*   **Data Orchestration**: Integrated toolkit for generating automated training datasets from dynamic text and image prompts.

## Setup and Installation

### Prerequisites
*   Python 3.10+
*   PyTorch 2.0+
*   CUDA-compatible GPU (16GB+ VRAM minimum)

### Cloud Deployment (Google Colab/Kaggle)
1. Clone the repository into the notebook environment:
   ```bash
   git clone https://github.com/AbinashBalaraman/Wan-Video-Generator.git
   ```
2. Install necessary tensor dependencies:
   ```bash
   pip install diffusers transformers accelerate
   ```
3. Select the required execution script based on the current hardware layout (e.g., `Wan22_Diffusers_T4.py` for T4 instances).
4. Run the generator pipeline to synthesize video output.

## License
Provided for portfolio demonstration and educational purposes.