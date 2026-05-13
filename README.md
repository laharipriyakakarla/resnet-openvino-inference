# ResNet-50 Inference Optimization on Intel Hardware using OpenVINO

Benchmarking and INT8 quantization of ResNet-50 image classification model 
across CPU, GPU, and NPU using Intel OpenVINO toolkit.

## Hardware
- **Processor:** Intel Core Ultra 7 256V
- **GPU:** Intel Arc 140V (8GB)
- **NPU:** Intel AI Boost (built-in Neural Processing Unit)

## What This Project Does
1. Loads a pretrained ResNet-50 model (ImageNet, 1000 classes)
2. Converts it from PyTorch → ONNX → OpenVINO IR format
3. Runs inference on CPU, GPU, and NPU and measures latency
4. Applies INT8 quantization using NNCF
5. Compares FP32 vs INT8 performance across all three devices

## Results

### FP32 Baseline Latency
| Device | Latency (ms) |
|--------|-------------|
| CPU | 30.27 |
| GPU | 3.18 |
| NPU | 3.31 |

GPU is ~10x faster than CPU for FP32 inference.

### FP32 vs INT8 After Quantization
| Device | FP32 (ms) | INT8 (ms) | Speedup |
|--------|-----------|-----------|---------|
| CPU | 54.50 | 13.41 | 4.06x |
| GPU | 2.05 | 2.43 | 0.84x |
| NPU | 3.45 | 1.83 | 1.88x |

**Key observations:**
- CPU benefits most from INT8 — 4x speedup due to SIMD integer instruction support
- NPU shows 1.88x speedup — purpose-built for low-precision AI inference workloads
- GPU shows no benefit — Intel Arc is optimized for FP32 graphics, not INT8 compute

## Hardware Insight
The GPU slowdown on INT8 is not a bug — it reflects real hardware behavior. 
Intel Arc GPU is designed for FP32 graphics workloads. The NPU (Neural Processing Unit), 
however, is specifically architected for low-precision AI inference, which is why 
it benefits from INT8 quantization. This mirrors design tradeoffs seen in dedicated 
AI accelerator chips like Google TPUs, which also favor low-precision arithmetic.

## Setup

```bash
pip install openvino nncf torch torchvision onnx onnxscript transformers
```

## Run

```bash
# Baseline benchmark across CPU, GPU, NPU
python resnet_demo.py

# INT8 quantization and comparison
python quantize_demo.py
```

## Tools & Libraries
- Intel OpenVINO 2026.1
- NNCF (Neural Network Compression Framework)
- PyTorch 2.11
- Python 3.11
