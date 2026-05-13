import time
import numpy as np
from openvino import Core
from torchvision.models import resnet50, ResNet50_Weights
import torch

# Load pretrained ResNet-50
print("Loading ResNet-50 model...")
model = resnet50(weights=ResNet50_Weights.DEFAULT)
model.eval()

# Export to ONNX
print("Converting to ONNX...")
dummy_input = torch.randn(1, 3, 224, 224)
torch.onnx.export(model, dummy_input, "resnet50.onnx",
                  input_names=["input"], output_names=["output"])
print("ONNX export done!")

# Load into OpenVINO
print("Loading into OpenVINO...")
ie = Core()
ov_model = ie.read_model("resnet50.onnx")

# Benchmark on CPU, GPU, NPU
results = {}
for device in ["CPU", "GPU", "NPU"]:
    compiled = ie.compile_model(ov_model, device)
    infer_req = compiled.create_infer_request()
    dummy = np.random.randn(1, 3, 224, 224).astype(np.float32)
    
    # Warmup
    infer_req.infer({"input": dummy})
    
    # Measure 20 runs
    start = time.time()
    for _ in range(20):
        infer_req.infer({"input": dummy})
    elapsed = (time.time() - start) / 20 * 1000
    results[device] = round(elapsed, 2)
    print(f"{device}: {elapsed:.2f} ms per inference")

print("\n--- Results ---")
for device, ms in results.items():
    print(f"{device}: {ms} ms")