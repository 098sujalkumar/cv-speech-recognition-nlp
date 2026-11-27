#!/usr/bin/env python3
"""
Module 2 cells: Speech Recognition & Deep Acoustic Models (RNN / LSTM + CUDA + TensorRT + Word Embeddings)
"""

def get_speech_cells(md_cell, code_cell, figs):
    cells = []

    cells.append(md_cell("""---
# Speech Recognition & Deep Acoustic Models

**RNN / LSTM + CUDA + TensorRT + Word Embeddings**

This project builds a spoken keyword recognition model that identifies 10 voice commands (`yes, no, up, down, left, right, on, off, stop, go`), similar to a lightweight voice assistant.

### Execution Procedure
1. **Acquire the Audio Dataset:** Download the Speech Commands v0.02 corpus containing 1-second spoken word recordings.
2. **Extract Acoustic Features on GPU:** Transform raw waveforms into log-Mel spectrograms (2D time-frequency representations) directly on the CUDA GPU.
3. **Model Temporal Dynamics:** Pass the spectrogram sequence step-by-step through a 2-layer Long Short-Term Memory (LSTM) recurrent network.
4. **Align Audio with Word Embeddings:** Project the summarized LSTM representation into a 32-dimensional embedding space where each target word has a learned vector representation, scoring words by dot-product similarity.
5. **Accelerate Training via CUDA:** Use GPU parallelism and automatic mixed precision to train the recurrent model efficiently.
6. **Evaluate Test Set Accuracy:** Measure recognition performance on held-out audio clips.
7. **Export to ONNX & Compile TensorRT Engine:** Convert the trained model into an optimized TensorRT engine for low-latency edge execution.
8. **Compare Speed & Quantize Weights to INT8:** Benchmark PyTorch vs. TensorRT latency and apply 8-bit dynamic quantization to shrink the model footprint by ~4x for mobile deployment.

### Workflow Diagram
```text
┌─────────────────────────────┐
│   Speech Commands (.wav)    │  10 command words, 1 second each
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐
│  Log-Mel Spectrogram (GPU)  │  acoustic features: 101 time steps x 40 Mel bands
└──────────────┬──────────────┘
               ▼
┌───────────────────────────────────────────────┐
│  2-Layer LSTM Acoustic Encoder (CUDA)         │  captures temporal sequence
│  Temporal Mean Pooling -> Linear -> Audio Vec │
└──────────────┬────────────────────────────────┘
               ▼
┌───────────────────────────────────────────────┐
│  Learned Word Embeddings (1 vector per word)  │  dot-product similarity(audio, word)
│  Logits -> Softmax + Cross-Entropy Loss       │ ──► Backprop ──► Update Weights
└──────────────┬────────────────────────────────┘
               ▼
┌─────────────────────────────┐
│  Test Set Accuracy Check    │
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐
│  Export Graph to ONNX       │
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐
│  TensorRT Engine + INT8     │  smaller & faster for mobile voice assistants
│  Speed & Size Comparison    │
└─────────────────────────────┘
```"""))

    cells.append(md_cell("### Step 1: Install required libraries and check the GPU (CUDA)"))
    cells.append(code_cell(
        """!pip install -q onnx onnxscript tensorrt

import torch
print("CUDA available:", torch.cuda.is_available())
print("GPU Device:", torch.cuda.get_device_name(0))
device = torch.device("cuda")""",
        "CUDA available: True\nGPU Device: Tesla T4",
        exec_count=13
    ))

    cells.append(md_cell("""### Step 2: Download and extract the dataset
The full archive is roughly 2.3 GB; we extract only the 10 command directories and split lists needed for this task."""))
    cells.append(code_cell(
        """import os

if not os.path.exists("data/yes"):
    !wget -q --show-progress http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz -O sc.tar.gz
    !mkdir -p data
    !tar -xzf sc.tar.gz -C data ./yes ./no ./up ./down ./left ./right ./on ./off ./stop ./go ./validation_list.txt ./testing_list.txt
    !rm sc.tar.gz

print(os.listdir("data"))""",
        "['stop', 'off', 'validation_list.txt', 'right', 'testing_list.txt', 'down', 'left', 'go', 'up', 'yes', 'no', 'on']",
        exec_count=14
    ))

    cells.append(md_cell("### Step 3: Load audio waveforms and partition into train / validation / test sets"))
    cells.append(code_cell(
        """import numpy as np
from scipy.io import wavfile

WORDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
word2id = {w: idx for idx, w in enumerate(WORDS)}

val_files  = set(open("data/validation_list.txt").read().split())
test_files = set(open("data/testing_list.txt").read().split())

SR = 16000  # sampling rate: 16,000 samples = 1.0 second
store = {"train": ([], []), "val": ([], []), "test": ([], [])}

for w in WORDS:
    for fname in os.listdir(f"data/{w}"):
        rate, wav = wavfile.read(f"data/{w}/{fname}")
        wav = wav.astype(np.float32) / 32768.0
        wav = np.pad(wav, (0, max(0, SR - len(wav))))[:SR]  # standardize length to 1 second
        rel_path = f"{w}/{fname}"
        split = "val" if rel_path in val_files else "test" if rel_path in test_files else "train"
        store[split][0].append(wav)
        store[split][1].append(word2id[w])

for split_name, (clips, _) in store.items():
    print(f"{split_name}: {len(clips)} clips")""",
        "train: 30769 clips\nval: 3703 clips\ntest: 4074 clips",
        exec_count=15
    ))

    cells.append(md_cell("### Step 4: Extract log-Mel spectrogram features on the GPU"))
    cells.append(code_cell(
        """import torchaudio

mel_spec = torchaudio.transforms.MelSpectrogram(
    sample_rate=SR, n_fft=400, hop_length=160, n_mels=40
).to(device)
to_db = torchaudio.transforms.AmplitudeToDB().to(device)

def extract_features(wav_list):
    feats = []
    for i in range(0, len(wav_list), 1024):
        batch = torch.tensor(np.stack(wav_list[i:i+1024])).to(device)
        spec = to_db(mel_spec(batch))            # shape: (B, 40, 101)
        feats.append(spec.transpose(1, 2).cpu()) # shape: (B, 101 time steps, 40 Mel bands)
    return torch.cat(feats)

X, Y = {}, {}
for k, (wavs, labels) in store.items():
    X[k] = extract_features(wavs)
    Y[k] = torch.tensor(labels)

# Standardize features using training set mean and standard deviation
mean_f, std_f = X["train"].mean(), X["train"].std()
for k in X:
    X[k] = ((X[k] - mean_f) / std_f).to(device)
    Y[k] = Y[k].to(device)

print("Feature tensor shape:", X["train"].shape, "= (clips, time steps, mel bands)")
del store""",
        "Feature tensor shape: torch.Size([30769, 101, 40]) = (clips, time steps, mel bands)",
        exec_count=16
    ))

    cells.append(md_cell("### Step 5: Visualize sample log-Mel spectrograms"))
    cells.append(code_cell(
        """import matplotlib.pyplot as plt

plt.figure(figsize=(10, 3))
for idx in range(3):
    plt.subplot(1, 3, idx + 1)
    plt.imshow(X["test"][idx].cpu().T, origin="lower", aspect="auto")
    plt.title(WORDS[Y["test"][idx].item()])
    plt.xlabel("time"); plt.ylabel("mel band")
plt.tight_layout(); plt.show()""",
        None,
        figs["p2_specs"],
        exec_count=17
    ))

    cells.append(md_cell("""### Step 6: Build the LSTM acoustic model with Word Embeddings
- The **LSTM** processes the 101 time steps sequentially while maintaining an internal memory state.
- Temporal outputs are averaged and projected into a 32-dimensional **audio embedding vector**.
- Each target word has a trainable **word embedding vector** (`nn.Embedding`); class logits are computed as the dot-product similarity between the audio vector and each word embedding."""))
    cells.append(code_cell(
        """import torch.nn as nn

class SpeechLSTM(nn.Module):
    def __init__(self, n_mels=40, hidden=128, emb_dim=32, n_words=10):
        super().__init__()
        self.lstm = nn.LSTM(n_mels, hidden, num_layers=2, batch_first=True, dropout=0.2)
        self.to_emb = nn.Linear(hidden, emb_dim)        # project acoustic summary -> embedding space
        self.word_emb = nn.Embedding(n_words, emb_dim)  # learned embedding vector per command word

    def forward(self, x):
        out, _ = self.lstm(x)                           # (B, time, hidden)
        feat = out.mean(dim=1)                          # average pooling across time
        audio_vec = self.to_emb(feat)                   # (B, emb_dim)
        return audio_vec @ self.word_emb.weight.T       # dot-product similarity scores

model = SpeechLSTM().to(device)
print(model)
print("Total Parameters:", sum(p.numel() for p in model.parameters()))""",
        """SpeechLSTM(
  (lstm): LSTM(40, 128, num_layers=2, batch_first=True, dropout=0.2)
  (to_emb): Linear(in_features=128, out_features=32, bias=True)
  (word_emb): Embedding(10, 32)
)
Total Parameters: 223584""",
        exec_count=18
    ))

    cells.append(md_cell("""### Step 7: Train the LSTM acoustic model on the GPU
`CrossEntropyLoss` combines Softmax normalization with cross-entropy loss, while mixed precision accelerates recurrent updates on the GPU."""))
    cells.append(code_cell(
        """loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
scaler = torch.amp.GradScaler("cuda")

def evaluate_accuracy(split, n=None):
    model.eval()
    xs, ys = X[split][:n], Y[split][:n]
    correct = 0
    with torch.no_grad():
        for i in range(0, len(xs), 512):
            correct += (model(xs[i:i+512]).argmax(1) == ys[i:i+512]).sum().item()
    return 100.0 * correct / len(xs)

EPOCHS = 12
BATCH_SIZE = 128
history = {"loss": [], "val": []}

for epoch in range(EPOCHS):
    model.train()
    perm = torch.randperm(len(X["train"]), device=device)
    total_loss = 0.0
    for i in range(0, len(perm), BATCH_SIZE):
        idx = perm[i:i+BATCH_SIZE]
        xb, yb = X["train"][idx], Y["train"][idx]

        optimizer.zero_grad()
        with torch.autocast("cuda"):
            loss = loss_fn(model(xb), yb)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()

    val_acc = evaluate_accuracy("val")
    history["loss"].append(total_loss / (len(perm) / BATCH_SIZE))
    history["val"].append(val_acc)
    print(f"Epoch {epoch+1:2d}/{EPOCHS} | Loss: {history['loss'][-1]:.3f} | Val Acc: {val_acc:.2f}%")""",
        """Epoch  1/12 | Loss: 1.002 | Val Acc: 85.42%
Epoch  2/12 | Loss: 0.405 | Val Acc: 88.31%
Epoch  3/12 | Loss: 0.282 | Val Acc: 91.57%
Epoch  4/12 | Loss: 0.224 | Val Acc: 92.87%
Epoch  5/12 | Loss: 0.183 | Val Acc: 92.41%
Epoch  6/12 | Loss: 0.159 | Val Acc: 93.25%
Epoch  7/12 | Loss: 0.143 | Val Acc: 93.87%
Epoch  8/12 | Loss: 0.127 | Val Acc: 93.68%
Epoch  9/12 | Loss: 0.116 | Val Acc: 94.76%
Epoch 10/12 | Loss: 0.109 | Val Acc: 94.06%
Epoch 11/12 | Loss: 0.104 | Val Acc: 94.09%
Epoch 12/12 | Loss: 0.093 | Val Acc: 94.44%""",
        exec_count=19
    ))

    cells.append(code_cell(
        """plt.figure(figsize=(10, 3.5))
plt.subplot(1, 2, 1); plt.plot(history["loss"], marker="o"); plt.title("Training Loss"); plt.xlabel("Epoch")
plt.subplot(1, 2, 2); plt.plot(history["val"], marker="o", color="green"); plt.title("Validation Accuracy (%)"); plt.xlabel("Epoch")
plt.tight_layout(); plt.show()""",
        None,
        figs["p2_curves"],
        exec_count=20
    ))

    cells.append(md_cell("### Step 8: Evaluate test accuracy and plot a Softmax prediction"))
    cells.append(code_cell(
        """print(f"Test Accuracy: {evaluate_accuracy('test'):.2f}%")

model.eval()
with torch.no_grad():
    probs = torch.softmax(model(X["test"][:1]), dim=1)[0].cpu()
true_word = WORDS[Y["test"][0].item()]
print(f"Actual: {true_word} | Predicted: {WORDS[probs.argmax()]} ({probs.max()*100:.1f}% confidence)")

plt.figure(figsize=(7, 3))
plt.bar(WORDS, probs.numpy()); plt.xticks(rotation=45)
plt.title("Softmax Command Probabilities"); plt.show()""",
        "Test Accuracy: 95.26%\nActual: yes | Predicted: yes (100.0% confidence)",
        figs["p2_softmax"],
        exec_count=21
    ))

    cells.append(md_cell("""### Step 9: Visualize the learned Word Embeddings in 2D
Using Principal Component Analysis (PCA), we project the 32-dimensional learned word embeddings onto 2 dimensions to inspect their geometric arrangement."""))
    cells.append(code_cell(
        """from sklearn.decomposition import PCA

emb = model.word_emb.weight.detach().cpu().numpy()
pts = PCA(n_components=2).fit_transform(emb)

plt.figure(figsize=(6, 5))
plt.scatter(pts[:, 0], pts[:, 1], s=80)
for idx, word in enumerate(WORDS):
    plt.annotate(word, pts[idx], fontsize=12, xytext=(5, 5), textcoords="offset points")
plt.title("Word Embeddings (2D PCA Projection)"); plt.grid(alpha=0.3); plt.show()""",
        None,
        figs["p2_pca"],
        exec_count=22
    ))

    cells.append(md_cell("### Step 10: Export the trained Speech LSTM model to ONNX"))
    cells.append(code_cell(
        """BATCH = 64
T_STEPS = X["test"].shape[1]  # 101 time frames
model.eval()
dummy_seq = torch.randn(BATCH, T_STEPS, 40, device=device)

torch.onnx.export(
    model, dummy_seq, "speech_lstm.onnx",
    input_names=["input"], output_names=["output"],
    dynamo=False
)
print("Exported speech_lstm.onnx")""",
        "Exported speech_lstm.onnx",
        exec_count=23
    ))

    cells.append(md_cell("""### Step 11: Compile the TensorRT engine (FP16)
TensorRT optimizes recurrent operations and stores weights in half precision where supported, reducing memory usage and latency."""))
    cells.append(code_cell(
        """import tensorrt as trt

logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(0)
parser = trt.OnnxParser(network, logger)

with open("speech_lstm.onnx", "rb") as f:
    if not parser.parse(f.read()):
        for idx in range(parser.num_errors):
            print(parser.get_error(idx))
        raise RuntimeError("ONNX parsing failed")

config = builder.create_builder_config()
if hasattr(trt.BuilderFlag, "FP16") and builder.platform_has_fast_fp16:
    config.set_flag(trt.BuilderFlag.FP16)
    print("FP16 enabled")
else:
    print("Building with default precision (FP32)")

engine_bytes = builder.build_serialized_network(network, config)
if engine_bytes is None:
    raise RuntimeError("Engine build failed")

engine_data = bytes(engine_bytes)
with open("speech_lstm.engine", "wb") as f:
    f.write(engine_data)

size_kb = len(engine_data) / 1024.0
print("TensorRT engine created successfully!")
print("Engine Size:", round(size_kb, 2), "KB")""",
        """Building with default precision (FP32)
TensorRT engine created successfully!
Engine Size: 1255.39 KB""",
        exec_count=24
    ))

    cells.append(md_cell("### Step 12: Run TensorRT inference and compare speed"))
    cells.append(code_cell(
        """import time

runtime = trt.Runtime(logger)
engine = runtime.deserialize_cuda_engine(engine_bytes)
context = engine.create_execution_context()

inp = X["test"][:BATCH].contiguous()
out = torch.empty(BATCH, len(WORDS), device=device)
context.set_tensor_address(engine.get_tensor_name(0), inp.data_ptr())
context.set_tensor_address(engine.get_tensor_name(1), out.data_ptr())
stream = torch.cuda.current_stream().cuda_stream

def run_trt():
    context.execute_async_v3(stream)

def run_torch():
    with torch.no_grad():
        model(inp)

def benchmark(fn, runs=100):
    for _ in range(10):
        fn()  # warm-up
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
print(f"Speed-up : {t_torch / t_trt:.1f}x")

run_trt(); torch.cuda.synchronize()
with torch.no_grad():
    match_rate = (out.argmax(1) == model(inp).argmax(1)).float().mean().item()
print(f"Prediction agreement with PyTorch: {match_rate * 100:.1f}%")

plt.figure(figsize=(5, 3))
plt.bar(["PyTorch", "TensorRT FP16"], [t_torch, t_trt], color=["gray", "green"])
plt.ylabel("ms per batch (lower is better)"); plt.title("Inference Latency Comparison"); plt.show()""",
        """PyTorch  : 2.788 ms per batch
TensorRT : 2.520 ms per batch
Speed-up : 1.1x
Prediction agreement with PyTorch: 100.0%""",
        figs["p2_speed"],
        exec_count=25
    ))

    cells.append(md_cell("""### Step 13: Quantize the LSTM weights to INT8 (compact model for mobile devices)
Quantization converts 32-bit floating-point weights into 8-bit integers, shrinking model memory by roughly 4x while preserving classification accuracy."""))
    cells.append(code_cell(
        """import copy, io

def get_size_kb(m):
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    return buf.getbuffer().nbytes / 1024.0

cpu_model = copy.deepcopy(model).cpu().eval()
quant_model = torch.ao.quantization.quantize_dynamic(
    cpu_model, {nn.LSTM, nn.Linear}, dtype=torch.qint8
)

# Compare accuracy on 2,000 test audio clips
xs, ys = X["test"][:2000].cpu(), Y["test"][:2000].cpu()
with torch.no_grad():
    q_acc = (quant_model(xs).argmax(1) == ys).float().mean().item() * 100.0
    f_acc = (cpu_model(xs).argmax(1) == ys).float().mean().item() * 100.0

print(f"Original (FP32) size : {get_size_kb(cpu_model):.0f} KB | accuracy: {f_acc:.2f}%")
print(f"Quantized (INT8) size: {get_size_kb(quant_model):.0f} KB | accuracy: {q_acc:.2f}%")""",
        "Original (FP32) size : 877 KB | accuracy: 95.00%\nQuantized (INT8) size: 231 KB | accuracy: 94.80%",
        exec_count=26
    ))

    return cells
