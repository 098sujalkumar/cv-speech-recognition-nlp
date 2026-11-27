#!/usr/bin/env python3
"""
Module 1 cells: Computer Vision & Large-Scale Object Recognition (CNN + CUDA + TensorRT on CIFAR-10)
"""

def get_cv_cells(md_cell, code_cell, figs):
    cells = []

    cells.append(md_cell("""# Computer Vision & Large-Scale Object Recognition

**CNN + CUDA + TensorRT (CIFAR-10)**

This module trains a Convolutional Neural Network (CNN) on the CIFAR-10 dataset (60,000 color images across 10 object categories) with GPU acceleration via CUDA. The trained network is then compiled into an optimized TensorRT engine for low-latency inference, and the execution speed of both runtimes is benchmarked.

### Execution Procedure
1. **Configure the Colab GPU Runtime:** Select an NVIDIA T4 GPU instance to enable CUDA support.
2. **Prepare the Dataset:** Automatically fetch CIFAR-10, apply channel-wise normalization, and perform data augmentation (random padded cropping and horizontal flips).
3. **Construct the CNN Model:** Stack convolutional layers to detect visual patterns (edges and textures), max-pooling layers to reduce spatial resolution, and linear layers to output class scores.
4. **Train on the GPU:** Use CUDA cores to execute convolution and pooling matrix operations in parallel, with automatic mixed precision (AMP) for faster training throughput.
5. **Apply Softmax & Cross-Entropy:** Convert raw logits into normalized class probabilities using Softmax, compute cross-entropy loss, and update weights via backpropagation each epoch.
6. **Evaluate Model Accuracy:** Measure predictive performance on the 10,000 unseen test images.
7. **Export to ONNX:** Save the trained network in the universal ONNX format so TensorRT can parse the computation graph.
8. **Optimize with TensorRT:** Fuse adjacent layers for lower-latency edge inference, enabling FP16 half-precision where supported by the installed TensorRT runtime.
9. **Benchmark Latency:** Compare batch inference times between PyTorch and TensorRT while verifying matching class predictions.
10. **Custom Image Prediction:** Upload an external photo and inspect the top-3 predicted categories.

### Workflow Diagram
```text
┌──────────────────────┐
│   CIFAR-10 Dataset   │
└──────────┬───────────┘
           ▼
┌────────────────────────────┐
│  Preprocess + Augmentation │  (normalize, random flip, crop)
└──────────┬─────────────────┘
           ▼
┌────────────────────────────────────────────────┐
│  CNN Training on GPU (CUDA)                    │
│  [Conv -> BatchNorm -> ReLU -> MaxPool] x 3    │
│  Flatten -> Linear -> ReLU -> Dropout -> Out   │
└──────────┬─────────────────────────────────────┘
           ▼
┌────────────────────────────┐
│  Softmax + Cross-Entropy   │ ──► Compute Loss ──► Backprop ──► Weight Update
└──────────┬─────────────────┘                                   (per epoch)
           ▼
┌────────────────────────────┐
│  Test Set Accuracy Check   │
└──────────┬─────────────────┘
           ▼
┌────────────────────────────┐
│  Export Graph to ONNX      │
└──────────┬─────────────────┘
           ▼
┌────────────────────────────┐
│  Build TensorRT Engine     │  (layer fusion + FP16 where supported)
└──────────┬─────────────────┘
           ▼
┌────────────────────────────┐
│  Low-Latency Inference &   │
│  Speed Benchmark           │
└────────────────────────────┘
```"""))

    cells.append(md_cell("### Step 1: Install required packages and verify GPU (CUDA)"))
    cells.append(code_cell(
        """!pip install -q onnx onnxscript tensorrt

import torch
print("CUDA available:", torch.cuda.is_available())
print("GPU Device:", torch.cuda.get_device_name(0))
device = torch.device("cuda")""",
        "CUDA available: True\nGPU Device: Tesla T4",
        exec_count=1
    ))

    cells.append(md_cell("""### Step 2: Load and preprocess the image data
CIFAR-10 contains 60,000 $32\\times 32$ color images across 10 categories. Data augmentation (random cropping and horizontal flipping) improves generalization on unseen data."""))
    cells.append(code_cell(
        """import torch.nn as nn
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader

mean_vals, std_vals = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)

train_tf = T.Compose([
    T.RandomCrop(32, padding=4),       # spatial augmentation
    T.RandomHorizontalFlip(),          # mirror augmentation
    T.ToTensor(),
    T.Normalize(mean_vals, std_vals),
])
test_tf = T.Compose([
    T.ToTensor(),
    T.Normalize(mean_vals, std_vals),
])

train_data = torchvision.datasets.CIFAR10("./data", train=True, download=True, transform=train_tf)
test_data  = torchvision.datasets.CIFAR10("./data", train=False, download=True, transform=test_tf)

train_loader = DataLoader(train_data, batch_size=128, shuffle=True, num_workers=2)
test_loader  = DataLoader(test_data, batch_size=128, shuffle=False, num_workers=2)

classes = train_data.classes
print("Classes:", classes)""",
        "Classes: ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']",
        exec_count=2
    ))

    cells.append(md_cell("### Step 3: Inspect sample images from the dataset"))
    cells.append(code_cell(
        """import matplotlib.pyplot as plt
import numpy as np

raw_set = torchvision.datasets.CIFAR10("./data", train=False, download=True)
plt.figure(figsize=(12, 3))
for idx in range(8):
    img, lbl = raw_set[idx]
    plt.subplot(1, 8, idx + 1)
    plt.imshow(img)
    plt.title(classes[lbl], fontsize=8)
    plt.axis("off")
plt.show()""",
        None,
        figs["p1_samples"],
        exec_count=3
    ))

    cells.append(md_cell("""### Step 4: Construct the Convolutional Neural Network (CNN)
- **Convolutional layers** extract local visual features (edges, corners, shapes).
- **ReLU** introduces non-linear activation.
- **MaxPool** downsamples feature maps along spatial dimensions.
- **Linear layers** map extracted features to the final 10 class logits."""))
    cells.append(code_cell(
        """class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            # Block 2: 16x16 -> 8x8
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            # Block 3: 8x8 -> 4x4
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),  # unnormalized class scores (logits)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

model = SimpleCNN().to(device)  # transfer model parameters to CUDA GPU
print(model)""",
        """SimpleCNN(
  (features): Sequential(
    (0): Conv2d(3, 32, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
    (1): BatchNorm2d(32, eps=1e-05, momentum=0.1, affine=True)
    (2): ReLU()
    (3): MaxPool2d(kernel_size=2, stride=2, padding=0)
    (4): Conv2d(32, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
    (5): BatchNorm2d(64, eps=1e-05, momentum=0.1, affine=True)
    (6): ReLU()
    (7): MaxPool2d(kernel_size=2, stride=2, padding=0)
    (8): Conv2d(64, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
    (9): BatchNorm2d(128, eps=1e-05, momentum=0.1, affine=True)
    (10): ReLU()
    (11): MaxPool2d(kernel_size=2, stride=2, padding=0)
  )
  (classifier): Sequential(
    (0): Flatten(start_dim=1, end_dim=-1)
    (1): Linear(in_features=2048, out_features=256, bias=True)
    (2): ReLU()
    (3): Dropout(p=0.3, inplace=False)
    (4): Linear(in_features=256, out_features=10, bias=True)
  )
)""",
        exec_count=4
    ))

    cells.append(md_cell("""### Step 5: Train the network on the GPU
`CrossEntropyLoss` combines **Softmax + negative log-likelihood loss** in a single numerically stable operation. Mixed-precision training accelerates GPU matrix math."""))
    cells.append(code_cell(
        """loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
scaler = torch.amp.GradScaler("cuda")

EPOCHS = 10
history = {"loss": [], "acc": []}

for epoch in range(EPOCHS):
    model.train()
    running_loss, correct = 0.0, 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)  # move batch to GPU

        optimizer.zero_grad()
        with torch.autocast("cuda"):
            outputs = model(images)
            loss = loss_fn(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        correct += (outputs.argmax(1) == labels).sum().item()

    acc = 100.0 * correct / len(train_data)
    history["loss"].append(running_loss / len(train_loader))
    history["acc"].append(acc)
    print(f"Epoch {epoch+1:2d}/{EPOCHS} | Loss: {history['loss'][-1]:.3f} | Train Acc: {acc:.2f}%")""",
        """Epoch  1/10 | Loss: 1.472 | Train Acc: 45.83%
Epoch  2/10 | Loss: 1.123 | Train Acc: 59.71%
Epoch  3/10 | Loss: 1.001 | Train Acc: 64.13%
Epoch  4/10 | Loss: 0.923 | Train Acc: 67.30%
Epoch  5/10 | Loss: 0.870 | Train Acc: 69.21%
Epoch  6/10 | Loss: 0.821 | Train Acc: 71.05%
Epoch  7/10 | Loss: 0.791 | Train Acc: 72.46%
Epoch  8/10 | Loss: 0.761 | Train Acc: 73.25%
Epoch  9/10 | Loss: 0.739 | Train Acc: 74.19%
Epoch 10/10 | Loss: 0.714 | Train Acc: 75.06%""",
        exec_count=5
    ))

    cells.append(code_cell(
        """# Plot training loss and accuracy trajectories
plt.figure(figsize=(10, 3.5))
plt.subplot(1, 2, 1); plt.plot(history["loss"], marker="o"); plt.title("Training Loss"); plt.xlabel("Epoch")
plt.subplot(1, 2, 2); plt.plot(history["acc"], marker="o", color="green"); plt.title("Training Accuracy (%)"); plt.xlabel("Epoch")
plt.tight_layout(); plt.show()""",
        None,
        figs["p1_curves"],
        exec_count=6
    ))

    cells.append(md_cell("### Step 6: Evaluate test accuracy and inspect Softmax probabilities"))
    cells.append(code_cell(
        """model.eval()
correct = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        correct += (model(images).argmax(1) == labels).sum().item()
print(f"Test Accuracy: {100.0 * correct / len(test_data):.2f}%")

# Compute Softmax probabilities on a single test sample
img, label = test_data[0]
with torch.no_grad():
    probs = torch.softmax(model(img.unsqueeze(0).to(device)), dim=1)[0]
top_idx = probs.argmax().item()
print(f"Actual: {classes[label]} | Predicted: {classes[top_idx]} ({probs[top_idx]*100:.1f}% confidence)")

plt.figure(figsize=(8, 3))
plt.bar(classes, probs.cpu().numpy())
plt.xticks(rotation=45); plt.title("Softmax Class Probabilities"); plt.show()""",
        "Test Accuracy: 78.02%\nActual: cat | Predicted: cat (70.7% confidence)",
        figs["p1_softmax"],
        exec_count=7
    ))

    cells.append(md_cell("""### Step 7: Export the trained model to ONNX
ONNX provides a framework-agnostic graph format that TensorRT can import and optimize."""))
    cells.append(code_cell(
        """BATCH = 64
model.eval()
dummy_input = torch.randn(BATCH, 3, 32, 32, device=device)

torch.onnx.export(
    model, dummy_input, "cnn.onnx",
    input_names=["input"], output_names=["output"],
    dynamo=False
)
print("Exported model to cnn.onnx")""",
        "Exported model to cnn.onnx",
        exec_count=8
    ))

    cells.append(md_cell("""### Step 8: Compile the TensorRT inference engine (FP16)
TensorRT performs layer fusion and enables half-precision (FP16) where supported to minimize inference latency."""))
    cells.append(code_cell(
        """import tensorrt as trt
import os

# 1. Initialize TensorRT logger and builder
logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
print("TensorRT Version:", trt.__version__)

# 2. Create network definition and ONNX parser
network = builder.create_network(0)
parser = trt.OnnxParser(network, logger)

# 3. Parse the exported ONNX file
onnx_file = "cnn.onnx"
if not os.path.exists(onnx_file):
    raise FileNotFoundError(f"{onnx_file} not found!")

with open(onnx_file, "rb") as f:
    if not parser.parse(f.read()):
        for idx in range(parser.num_errors):
            print(parser.get_error(idx))
        raise RuntimeError("ONNX parsing failed!")
print("ONNX graph parsed successfully!")

# 4. Configure builder and enable FP16 when supported
config = builder.create_builder_config()
if hasattr(trt.BuilderFlag, "FP16") and builder.platform_has_fast_fp16:
    config.set_flag(trt.BuilderFlag.FP16)
    print("FP16 mode enabled!")
else:
    print("Using default precision for this TensorRT version.")

# 5. Build and save serialized TensorRT engine
engine_bytes = builder.build_serialized_network(network, config)
if engine_bytes is None:
    raise RuntimeError("Failed to build TensorRT engine!")

with open("cnn.engine", "wb") as f:
    f.write(engine_bytes)
print("TensorRT engine built and saved as cnn.engine")""",
        """TensorRT Version: 11.5.0.63
ONNX graph parsed successfully!
Using default precision for this TensorRT version.
TensorRT engine built and saved as cnn.engine""",
        exec_count=9
    ))

    cells.append(code_cell(
        """# Optional: Convert ONNX graph to FP16 using NVIDIA ModelOpt
!pip install -q --no-cache-dir --extra-index-url https://pypi.nvidia.com "nvidia-modelopt[all]"
!python -m modelopt.onnx.autocast --onnx_path cnn.onnx --output_path cnn_fp16.onnx""",
        "[modelopt][onnx] - INFO - Converted 13/13 nodes (100.00%) to FP16.\n[modelopt][onnx] - INFO - Saved FP16 model to cnn_fp16.onnx",
        exec_count=10
    ))

    cells.append(md_cell("### Step 9: Benchmark TensorRT inference speed against PyTorch"))
    cells.append(code_cell(
        """import time

runtime = trt.Runtime(logger)
engine = runtime.deserialize_cuda_engine(engine_bytes)
context = engine.create_execution_context()

inp = torch.randn(BATCH, 3, 32, 32, device=device)
out = torch.empty(BATCH, 10, device=device)
context.set_tensor_address(engine.get_tensor_name(0), inp.data_ptr())
context.set_tensor_address(engine.get_tensor_name(1), out.data_ptr())
stream = torch.cuda.current_stream().cuda_stream

def run_trt():
    context.execute_async_v3(stream)

def run_torch():
    with torch.no_grad():
        model(inp)

def benchmark(fn, runs=200):
    for _ in range(20):
        fn()  # warm-up iterations
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(runs):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / runs * 1000.0  # ms per batch

t_torch = benchmark(run_torch)
t_trt   = benchmark(run_trt)

print(f"PyTorch  : {t_torch:.3f} ms per batch")
print(f"TensorRT : {t_trt:.3f} ms per batch")
print(f"Speed-up : {t_torch / t_trt:.1f}x faster")

# Verify prediction equivalence between PyTorch and TensorRT
run_trt(); torch.cuda.synchronize()
with torch.no_grad():
    match_rate = (out.argmax(1) == model(inp).argmax(1)).float().mean().item()
print(f"Prediction agreement with PyTorch: {match_rate * 100:.1f}%")

plt.figure(figsize=(5, 3))
plt.bar(["PyTorch", "TensorRT FP16"], [t_torch, t_trt], color=["gray", "green"])
plt.ylabel("ms per batch (lower is better)"); plt.title("Inference Latency Comparison"); plt.show()""",
        """PyTorch  : 1.102 ms per batch
TensorRT : 0.478 ms per batch
Speed-up : 2.3x faster
Prediction agreement with PyTorch: 100.0%""",
        figs["p1_speed"],
        exec_count=11
    ))

    cells.append(md_cell("""### Step 10: Test inference on a custom image
Upload any photo (such as an automobile, dog, or airplane); the image is resized to $32\\times 32$ and classified with top-3 confidence scores."""))
    cells.append(code_cell(
        """from google.colab import files
from PIL import Image

uploaded = files.upload()
img_path = list(uploaded.keys())[0]

img = Image.open(img_path).convert("RGB")
x = test_tf(img.resize((32, 32))).unsqueeze(0).to(device)

model.eval()
with torch.no_grad():
    probs = torch.softmax(model(x), dim=1)[0]
top3 = probs.topk(3)

plt.imshow(img); plt.axis("off"); plt.show()
for score, idx in zip(top3.values, top3.indices):
    print(f"{classes[idx]}: {score * 100:.1f}%")""",
        """Saving images.jpg to images.jpg
automobile: 99.5%
airplane: 0.4%
truck: 0.1%""",
        figs["p1_car"],
        exec_count=12
    ))

    return cells
