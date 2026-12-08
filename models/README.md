# Preparing the model

English | [日本語](README_ja.md)

How to build the TensorRT engine used by las2_ros2 from the public LiteAnyStereoV2 checkpoints.
This directory is excluded from the colcon build (`COLCON_IGNORE`). Fetched and generated files (`.upstream/`, `.venv/`, `checkpoints/`, `onnx/`, `engines/`) are not tracked by git.

## Model

| Item | Details |
|---|---|
| Model | LiteAnyStereoV2 ([TomTomTommi/LiteAnyStereo](https://github.com/TomTomTommi/LiteAnyStereo); weights at [tomtomtommi/LiteAnyStereoV2](https://huggingface.co/tomtomtommi/LiteAnyStereoV2)) |
| License | MIT (both code and weights) |
| Sizes | S / M / L / H (H is iterative) |

For reproducibility, `export_onnx.sh` fetches a pinned upstream commit and a pinned Hugging Face revision.

## Requirements

- [uv](https://docs.astral.sh/uv/getting-started/installation/) (creates the Python environment for the ONNX export in `.venv/`; about 1 GB including CPU PyTorch; nothing is installed into the system Python)
- `trtexec` (`libnvinfer-bin` from apt)

## Steps

```bash
cd <las2_ros2 directory>/models

# 1. Create the ONNX (fetch the upstream source and checkpoint, create the Python environment, export, compare with PyTorch)
./export_onnx.sh m
#   -> onnx/las2_m_480x864.onnx

# 2. Convert to a TensorRT engine (FP16)
./build_engine.sh onnx/las2_m_480x864.onnx
#   -> engines/las2_m_480x864_fp16.engine

# 3. Launch with the generated engine
ros2 launch las2_ros2 las2.launch.py \
  engine_path:=<las2_ros2 directory>/models/engines/las2_m_480x864_fp16.engine
```

- At the end of `export_onnx.sh`, the upstream `verify_onnx.py` prints the output difference between ONNX and PyTorch (`allclose(1e-4): True` means they match).
- The resolution can be changed with `--height` / `--width` (multiples of 32). With the default 480×864, the 848×480 images of the D405 / D435i are processed without downscaling, and the 1280×800 images of the Gemini 305 are downscaled to 768×480.
- An engine depends on the GPU and the TensorRT version. Build it on the PC that runs it, and rebuild it when the GPU or TensorRT changes.

## Per-size reference

Measured on an RTX 3060 Laptop GPU / TensorRT 10.16 / FP16 / 480×864.

| Size | ONNX | Engine build | Node GPU time / frame | FP16 vs FP32 disparity difference (p99) |
|---|---|---|---|---|
| S | 24 MB | about 4.5 min | 9.8 ms | 0.11 px |
| M | 42 MB | about 4.5 min | 12.4 ms | 0.08 px |
| L | 109 MB | about 4.5 min | 19.6 ms | 0.09 px |
| H | 48 MB | about 8 min | 27.5 ms | 0.17 px |

- GPU time is for 848×480 mono8 input and covers everything from the image upload to depth and point cloud generation (`GPU ... ms` in the node log).
- The FP16 vs FP32 difference compares the disparity from TensorRT (FP16) and ONNX Runtime (FP32) on the same input.
