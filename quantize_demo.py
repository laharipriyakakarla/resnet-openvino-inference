import time
import numpy as np
from openvino import Core, serialize
import openvino as ov
import nncf

# Load the ONNX model into OpenVINO
ie = Core()
ov_model = ie.read_model("resnet50.onnx")

# Create a small calibration dataset (random — good enough for demo)
def calibration_dataset():
    for _ in range(30):
        yield {"input": np.random.randn(1, 3, 224, 224).astype(np.float32)}

# Quantize to INT8
print("Quantizing to INT8...")
quantized_model = nncf.quantize(ov_model, nncf.Dataset(calibration_dataset()))
print("Quantization done!")

# Save quantized model
serialize(quantized_model, "resnet50_int8.xml")
print("Saved as resnet50_int8.xml")

# Benchmark original vs quantized on GPU and NPU
def benchmark(model, device, label):
    compiled = ie.compile_model(model, device)
    req = compiled.create_infer_request()
    dummy = np.random.randn(1, 3, 224, 224).astype(np.float32)
    req.infer({"input": dummy})  # warmup
    start = time.time()
    for _ in range(20):
        req.infer({"input": dummy})
    ms = (time.time() - start) / 20 * 1000
    print(f"{label} on {device}: {ms:.2f} ms")
    return ms

print("\n--- Benchmark: FP32 vs INT8 ---")
for device in ["CPU", "GPU", "NPU"]:
    fp32 = benchmark(ov_model, device, "FP32")
    int8 = benchmark(quantized_model, device, "INT8")
    speedup = fp32 / int8
    print(f"  → Speedup on {device}: {speedup:.2f}x\n")