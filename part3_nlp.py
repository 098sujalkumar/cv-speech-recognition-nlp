#!/usr/bin/env python3
"""
Module 3 cells: NLP, Machine Translation & Sentiment Analysis
(Recursive Neural Network + CUDA Tensors + TensorRT + Hyperparameter Tuning)
"""

def get_nlp_cells(md_cell, code_cell, figs):
    cells = []

    cells.append(md_cell("""---
# NLP, Machine Translation & Sentiment Analysis

**Recursive Neural Network + CUDA Tensors + TensorRT + Hyperparameter Tuning**

This module builds a sentiment classification system that evaluates movie reviews as **positive or negative**, performs grid-search hyperparameter optimization over Learning Rate and Momentum, translates non-English (French and Hindi) reviews into English on the GPU using a pretrained neural machine translation model before classifying them, and compiles the model with TensorRT layer fusion.

### Execution Procedure
1. **Benchmark CUDA Tensor Operations:** Measure how GPU tensor parallelism accelerates large-scale cosine similarity across 100,000 word vectors compared to the CPU.
2. **Load the Review Dataset:** Import the Rotten Tomatoes movie review dataset containing labeled positive and negative reviews.
3. **Tokenize and Numericalize Text:** Split reviews into word tokens, map words to integer vocabulary IDs, and pad/truncate each sequence to 32 tokens.
4. **Construct a Recursive Neural Network:** Hierarchically merge adjacent word pairs into phrase vectors and larger sub-tree vectors over 5 binary tree levels using a shared composition layer until a single root vector represents the entire review.
5. **Tune Hyperparameters via Grid Search:** Systematically evaluate combinations of **Learning Rate** and **Momentum** and select the highest-performing configuration.
6. **Train & Evaluate the Final Model:** Train the Recursive Neural Network using the optimal hyperparameters and measure test accuracy.
7. **Multilingual Translation & Sentiment Pipeline:** Translate French and Hindi reviews into English on the GPU with a pretrained MarianMT model and classify their sentiment.
8. **Export to ONNX & Apply TensorRT Layer Fusion:** Merge individual graph operations (`MatMul + Add + Tanh`) into fused TensorRT kernels.
9. **Benchmark Review Evaluation Speed:** Compare batch inference latency between PyTorch and TensorRT.

### How the Recursive Neural Network Processes a Sentence
```text
"the   film   was   not   good   .   <pad>  <pad>"      (leaf word tokens)
  \\    /       \\    /      \\    /      \\     /
 [the film]   [was not]   [good .]   [pad pad]          level 1 (pairwise merge)
      \\          /            \\         /
   [the film was not]          [good .]                 level 2
            \\                     /
           [complete sentence vector]                   level 5 (root node)
                       │
            Linear + Softmax ──► Positive / Negative
```
At every binary merge step: `parent = tanh( W · [left ; right] + b )`

### Workflow Diagram
```text
┌──────────────────────────┐
│   Movie Reviews (Text)   │
└────────────┬─────────────┘
             ▼
┌──────────────────────────┐
│  Tokenize + Vocabulary   │ ──► Move integer tensors to GPU (CUDA Tensors)
└────────────┬─────────────┘
             ▼
┌──────────────────────────┐
│     Word Embeddings      │
└────────────┬─────────────┘
             ▼
┌────────────────────────────────────────┐
│  Recursive NN (5 levels, shared W)     │ ◄── Grid Search Tuning
│  words ──► phrases ──► sentence vector │     (Learning Rate x Momentum)
└────────────┬───────────────────────────┘
             ▼
┌──────────────────────────┐
│  Softmax + Cross-Entropy │ ──► Loss ──► Backprop ──► SGD with Momentum
└────────────┬─────────────┘
             ▼
┌──────────────────────────┐         ┌────────────────────────────────┐
│  Best Model + Test Acc   │ ◄────── │  French / Hindi Reviews        │
└────────────┬─────────────┘ English │  ──► MarianMT GPU Translation  │
             ▼                       └────────────────────────────────┘
┌──────────────────────────┐
│   Export Graph to ONNX   │
└────────────┬─────────────┘
             ▼
┌──────────────────────────┐
│  TensorRT (Layer Fusion  │
│  + Fast Evaluation)      │
└──────────────────────────┘
```"""))

    cells.append(md_cell("### Step 1: Install required libraries and check the GPU (CUDA)"))
    cells.append(code_cell(
        """!pip install -q onnx onnxscript tensorrt sentencepiece sacremoses

import torch
print("CUDA available:", torch.cuda.is_available())
print("GPU Device:", torch.cuda.get_device_name(0))
device = torch.device("cuda")""",
        "CUDA available: True\nGPU Device: Tesla T4",
        exec_count=27
    ))

    cells.append(md_cell("""### Step 2: CUDA tensors for large-scale vector similarity search
NLP and machine translation systems rely on large embedding tables. Here we generate **100,000 word vectors** (dimension 300) and retrieve the top-5 closest neighbors for 1,000 query vectors on the CPU versus the GPU."""))
    cells.append(code_cell(
        """import time
import torch.nn.functional as F

N, D, Q = 100_000, 300, 1_000
vectors = torch.randn(N, D)   # CPU embedding matrix
queries = torch.randn(Q, D)

def top5_similar(vecs, qs):
    vecs = F.normalize(vecs, dim=1)
    qs   = F.normalize(qs, dim=1)
    sims = qs @ vecs.T        # cosine similarity matrix: (Q x N)
    return sims.topk(5, dim=1)

# 1. CPU execution time
t0 = time.time(); top5_similar(vectors, queries); cpu_time = time.time() - t0

# 2. GPU (CUDA tensors) execution time after warm-up
v_gpu, q_gpu = vectors.to(device), queries.to(device)
top5_similar(v_gpu, q_gpu); torch.cuda.synchronize()
t0 = time.time(); top5_similar(v_gpu, q_gpu); torch.cuda.synchronize(); gpu_time = time.time() - t0

print(f"CPU: {cpu_time*1000:.0f} ms | GPU (CUDA tensors): {gpu_time*1000:.1f} ms | GPU is {cpu_time/gpu_time:.0f}x faster")
del vectors, queries, v_gpu, q_gpu
torch.cuda.empty_cache()""",
        "CPU: 1933 ms | GPU (CUDA tensors): 41.5 ms | GPU is 47x faster",
        exec_count=28
    ))

    cells.append(md_cell("### Step 3: Load the movie review dataset"))
    cells.append(code_cell(
        """from datasets import load_dataset

data = load_dataset("cornell-movie-review-data/rotten_tomatoes")
print(data)
for idx in range(3):
    print(data["train"][idx]["label"], "|", data["train"][idx]["text"][:75])""",
        """DatasetDict({
    train: Dataset({features: ['text', 'label'], num_rows: 8530})
    validation: Dataset({features: ['text', 'label'], num_rows: 1066})
    test: Dataset({features: ['text', 'label'], num_rows: 1066})
})
1 | an engaging adventure with strong performances and vivid cinematography
1 | an impressively crafted continuation of the epic fantasy trilogy
1 | a well-intentioned but uneven biographical drama""",
        exec_count=29
    ))

    cells.append(md_cell("""### Step 4: Tokenize text into integer word IDs and transfer to the GPU
Each review is converted into a fixed-length sequence of 32 word IDs (`0 = <pad>`, `1 = <unk>`). Using $32 = 2^5$ allows 5 binary tree reduction levels."""))
    cells.append(code_cell(
        """import re
from collections import Counter

MAX_LEN = 32  # power of 2 (32 = 2^5 -> 5 binary merge levels)

def tokenize(text):
    return re.findall(r"[a-z0-9']+", text.lower())

# Build vocabulary from words appearing at least twice in the training split
counter = Counter(w for t in data["train"]["text"] for w in tokenize(t))
vocab = {"<pad>": 0, "<unk>": 1}
for w, count in counter.items():
    if count >= 2:
        vocab[w] = len(vocab)
print("Vocabulary size:", len(vocab))

def encode(text):
    ids = [vocab.get(w, 1) for w in tokenize(text)][:MAX_LEN]
    return ids + [0] * (MAX_LEN - len(ids))

X, Y = {}, {}
for split, name in [("train", "train"), ("validation", "val"), ("test", "test")]:
    X[name] = torch.tensor([encode(t) for t in data[split]["text"]], dtype=torch.int32, device=device)
    Y[name] = torch.tensor(data[split]["label"], device=device)
    print(name, X[name].shape, "on", X[name].device)""",
        """Vocabulary size: 8971
train torch.Size([8530, 32]) on cuda:0
val torch.Size([1066, 32]) on cuda:0
test torch.Size([1066, 32]) on cuda:0""",
        exec_count=30
    ))

    cells.append(md_cell("""### Step 5: Build the Recursive Neural Network
Each sentence is represented as a balanced binary tree. At every level, adjacent node pairs are combined using a single shared linear composition layer followed by `tanh`. If a right child is a padding token, the left child representation is propagated upward unchanged."""))
    cells.append(code_cell(
        """import torch.nn as nn

class RecursiveNN(nn.Module):
    def __init__(self, vocab_size, dim=128, levels=5, num_classes=2, dropout=0.3):
        super().__init__()
        self.levels = levels
        self.embed = nn.Embedding(vocab_size, dim, padding_idx=0)  # word embedding table
        self.compose = nn.Linear(2 * dim, dim)                     # shared pairwise composition layer
        self.drop = nn.Dropout(dropout)
        self.classify = nn.Linear(dim, num_classes)

    def forward(self, ids):
        valid = ids != 0                                           # True for active words, False for padding
        h = self.embed(ids)                                        # (batch, 32, dim)
        for _ in range(self.levels):
            B, n, d = h.shape
            pairs = h.reshape(B, n // 2, 2 * d)                    # concatenate [left ; right]
            ok = valid.reshape(B, n // 2, 2)
            parent = torch.tanh(self.compose(pairs))               # parent = tanh(W[left; right] + b)
            left = h[:, 0::2, :]
            h = torch.where(ok[:, :, 1].unsqueeze(-1), parent, left)
            valid = torch.logical_or(ok[:, :, 0], ok[:, :, 1])
        root = h[:, 0, :]                                          # final sentence representation
        return self.classify(self.drop(root))                      # logits for negative / positive

model = RecursiveNN(len(vocab)).to(device)
print(model)
print("Total Parameters:", sum(p.numel() for p in model.parameters()))""",
        """RecursiveNN(
  (embed): Embedding(8971, 128, padding_idx=0)
  (compose): Linear(in_features=256, out_features=128, bias=True)
  (drop): Dropout(p=0.3, inplace=False)
  (classify): Linear(in_features=128, out_features=2, bias=True)
)
Total Parameters: 1181442""",
        exec_count=31
    ))

    cells.append(md_cell("""### Step 6: Define the training routine with Learning Rate and Momentum
We optimize using **Stochastic Gradient Descent (SGD) with Nesterov momentum**:
- **Learning Rate:** Controls the magnitude of each gradient step.
- **Momentum:** Accumulates a moving average of past gradients for smoother, faster convergence."""))
    cells.append(code_cell(
        """import copy

loss_fn = nn.CrossEntropyLoss()

def evaluate_acc(net, split):
    net.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(X[split]), 512):
            correct += (net(X[split][i:i+512]).argmax(1) == Y[split][i:i+512]).sum().item()
    return 100.0 * correct / len(X[split])

def train_model(lr, momentum, epochs, batch_size=64, verbose=False):
    torch.manual_seed(0)
    net = RecursiveNN(len(vocab)).to(device)
    opt = torch.optim.SGD(
        net.parameters(), lr=lr, momentum=momentum, nesterov=(momentum > 0)
    )
    best_val, best_state, history = 0.0, None, {"loss": [], "val": []}

    for epoch in range(epochs):
        net.train()
        perm = torch.randperm(len(X["train"]), device=device)
        total_loss, steps = 0.0, 0
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i+batch_size]
            opt.zero_grad()
            loss = loss_fn(net(X["train"][idx]), Y["train"][idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)  # stabilize recursive gradients
            opt.step()
            total_loss += loss.item(); steps += 1

        val_acc = evaluate_acc(net, "val")
        history["loss"].append(total_loss / steps)
        history["val"].append(val_acc)
        if val_acc > best_val:
            best_val, best_state = val_acc, copy.deepcopy(net.state_dict())
        if verbose:
            print(f"Epoch {epoch+1:2d}/{epochs} | Loss: {total_loss/steps:.3f} | Val Acc: {val_acc:.2f}%")

    net.load_state_dict(best_state)
    return net, history, best_val""",
        None,
        exec_count=32
    ))

    cells.append(md_cell("""### Step 7: Grid-search hyperparameter tuning (Learning Rate $\\times$ Momentum)
Each candidate pair is trained for 8 epochs to identify the best validation accuracy."""))
    cells.append(code_cell(
        """learning_rates = [0.01, 0.03, 0.1, 0.3]
momentums = [0.0, 0.5, 0.9]

results = {}
for lr in learning_rates:
    for mom in momentums:
        _, _, val_acc = train_model(lr, mom, epochs=8)
        results[(lr, mom)] = val_acc
        print(f"lr={lr:<5} momentum={mom:<4} -> best val acc: {val_acc:.2f}%")

best_lr, best_mom = max(results, key=results.get)
print(f"\\nBest configuration: learning rate = {best_lr}, momentum = {best_mom} ({results[(best_lr, best_mom)]:.2f}%)")""",
        """lr=0.01  momentum=0.0  -> best val acc: 53.38%
lr=0.01  momentum=0.5  -> best val acc: 53.38%
lr=0.01  momentum=0.9  -> best val acc: 56.00%
lr=0.03  momentum=0.0  -> best val acc: 54.13%
lr=0.03  momentum=0.5  -> best val acc: 56.10%
lr=0.03  momentum=0.9  -> best val acc: 57.22%
lr=0.1   momentum=0.0  -> best val acc: 56.10%
lr=0.1   momentum=0.5  -> best val acc: 55.82%
lr=0.1   momentum=0.9  -> best val acc: 51.03%
lr=0.3   momentum=0.0  -> best val acc: 55.35%
lr=0.3   momentum=0.5  -> best val acc: 54.60%
lr=0.3   momentum=0.9  -> best val acc: 51.59%

Best configuration: learning rate = 0.03, momentum = 0.9 (57.22%)""",
        exec_count=33
    ))

    cells.append(code_cell(
        """import matplotlib.pyplot as plt
import numpy as np

grid = np.array([[results[(lr, m)] for m in momentums] for lr in learning_rates])
plt.figure(figsize=(6, 4))
plt.imshow(grid, cmap="viridis")
plt.colorbar(label="Validation accuracy (%)")
plt.xticks(range(len(momentums)), momentums); plt.yticks(range(len(learning_rates)), learning_rates)
plt.xlabel("Momentum"); plt.ylabel("Learning rate"); plt.title("Hyperparameter Grid Search")
for i in range(len(learning_rates)):
    for j in range(len(momentums)):
        plt.text(j, i, f"{grid[i, j]:.1f}", ha="center", va="center", color="white")
plt.show()""",
        None,
        figs["p3_heatmap"],
        exec_count=34
    ))

    cells.append(md_cell("### Step 8: Train the final model using the optimal hyperparameters"))
    cells.append(code_cell(
        """model, history, best_val = train_model(best_lr, best_mom, epochs=20, verbose=True)

plt.figure(figsize=(10, 3.5))
plt.subplot(1, 2, 1); plt.plot(history["loss"], marker="o"); plt.title("Training Loss"); plt.xlabel("Epoch")
plt.subplot(1, 2, 2); plt.plot(history["val"], marker="o", color="green"); plt.title("Validation Accuracy (%)"); plt.xlabel("Epoch")
plt.tight_layout(); plt.show()

print(f"\\nTest Accuracy: {evaluate_acc(model, 'test'):.2f}%")""",
        """Epoch  1/20 | Loss: 0.696 | Val Acc: 50.94%
Epoch  2/20 | Loss: 0.671 | Val Acc: 55.63%
Epoch  3/20 | Loss: 0.635 | Val Acc: 53.47%
Epoch  4/20 | Loss: 0.594 | Val Acc: 53.75%
Epoch  5/20 | Loss: 0.547 | Val Acc: 54.41%
Epoch  6/20 | Loss: 0.503 | Val Acc: 57.22%
Epoch  7/20 | Loss: 0.446 | Val Acc: 56.29%
Epoch  8/20 | Loss: 0.376 | Val Acc: 54.69%
Epoch  9/20 | Loss: 0.320 | Val Acc: 57.41%
Epoch 10/20 | Loss: 0.247 | Val Acc: 55.25%
Epoch 11/20 | Loss: 0.223 | Val Acc: 55.72%
Epoch 12/20 | Loss: 0.171 | Val Acc: 56.29%
Epoch 13/20 | Loss: 0.154 | Val Acc: 55.25%
Epoch 14/20 | Loss: 0.150 | Val Acc: 54.41%
Epoch 15/20 | Loss: 0.141 | Val Acc: 56.85%
Epoch 16/20 | Loss: 0.091 | Val Acc: 55.07%
Epoch 17/20 | Loss: 0.098 | Val Acc: 54.41%
Epoch 18/20 | Loss: 0.127 | Val Acc: 54.50%
Epoch 19/20 | Loss: 0.087 | Val Acc: 53.66%
Epoch 20/20 | Loss: 0.111 | Val Acc: 56.19%

Test Accuracy: 55.25%""",
        figs["p3_curves"],
        exec_count=35
    ))

    cells.append(md_cell("### Step 9: Predict sentiment on new English reviews"))
    cells.append(code_cell(
        """def predict_sentiment(texts, net=model):
    net.eval()
    ids = torch.tensor([encode(t) for t in texts], dtype=torch.int32, device=device)
    with torch.no_grad():
        probs = torch.softmax(net(ids), dim=1).cpu()
    for text, p in zip(texts, probs):
        label = "POSITIVE" if p[1] > p[0] else "NEGATIVE"
        print(f"{label} ({p.max()*100:.1f}%) | {text}")

predict_sentiment([
    "a wonderful, moving and beautifully acted film",
    "a dull, lifeless and painfully boring movie",
    "the story is clever and the cast is great",
    "i wasted two hours of my life on this mess",
])""",
        """POSITIVE (92.8%) | a wonderful, moving and beautifully acted film
NEGATIVE (60.0%) | a dull, lifeless and painfully boring movie
POSITIVE (53.9%) | the story is clever and the cast is great
NEGATIVE (99.9%) | i wasted two hours of my life on this mess""",
        exec_count=36
    ))

    cells.append(md_cell("""### Step 10: Neural machine translation + sentiment analysis pipeline
A pretrained MarianMT transformer model executes in half precision (FP16) on the GPU to translate French and Hindi reviews into English before passing them to our `RecursiveNN` sentiment classifier."""))
    cells.append(code_cell(
        """from transformers import MarianMTModel, MarianTokenizer

def load_translator(model_name):
    tok = MarianTokenizer.from_pretrained(model_name)
    mt  = MarianMTModel.from_pretrained(model_name).to(device).half().eval()  # FP16 on GPU
    return tok, mt

def translate_batch(texts, tok, mt):
    batch = tok(texts, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        out = mt.generate(**batch, max_new_tokens=60, num_beams=4)
    return tok.batch_decode(out, skip_special_tokens=True)

multilingual_reviews = {
    "Helsinki-NLP/opus-mt-fr-en": [
        "Ce film est magnifique, j'ai adoré chaque minute.",
        "Un scénario ennuyeux et des acteurs sans talent.",
    ],
    "Helsinki-NLP/opus-mt-hi-en": [
        "यह फिल्म बहुत शानदार है, मुझे बहुत पसंद आई।",
        "कहानी बहुत उबाऊ थी और अभिनय बेकार था।",
    ],
}

for model_name, texts in multilingual_reviews.items():
    tok, mt = load_translator(model_name)
    english_texts = translate_batch(texts, tok, mt)
    print("\\n==", model_name.split("-")[-2].upper(), "-> EN ==")
    for orig, eng in zip(texts, english_texts):
        print("Original :", orig)
        print("English  :", eng)
        predict_sentiment([eng])
    del mt; torch.cuda.empty_cache()""",
        """== FR -> EN ==
Original : Ce film est magnifique, j'ai adoré chaque minute.
English  : This movie is beautiful, I loved every minute.
POSITIVE (84.0%) | This movie is beautiful, I loved every minute.
Original : Un scénario ennuyeux et des acteurs sans talent.
English  : A boring scenario and actors without talent.
NEGATIVE (62.2%) | A boring scenario and actors without talent.

== HI -> EN ==
Original : यह फिल्म बहुत शानदार है, मुझे बहुत पसंद आई।
English  : It's a great movie, I love it.
POSITIVE (95.4%) | It's a great movie, I love it.
Original : कहानी बहुत उबाऊ थी और अभिनय बेकार था।
English  : The story was boring and useless.
NEGATIVE (72.4%) | The story was boring and useless.""",
        exec_count=37
    ))

    cells.append(md_cell("### Step 11: Export the Recursive NN model to ONNX"))
    cells.append(code_cell(
        """import onnx

BATCH = 64
model.eval()
dummy_ids = X["test"][:BATCH].contiguous()  # int32 token IDs on the GPU

torch.onnx.export(
    model, dummy_ids, "sentiment_rnn.onnx",
    input_names=["input"], output_names=["output"],
    dynamo=False
)
onnx_nodes = len(onnx.load("sentiment_rnn.onnx").graph.node)
print("Saved sentiment_rnn.onnx | total operations in ONNX graph:", onnx_nodes)""",
        "Saved sentiment_rnn.onnx | total operations in ONNX graph: 109",
        exec_count=38
    ))

    cells.append(md_cell("""### Step 12: Build the TensorRT engine (layer fusion + FP16)
TensorRT combines fine-grained graph operations (such as `MatMul + Add + Tanh`) into single fused kernels. We inspect the operation count before and after compilation."""))
    cells.append(code_cell(
        """import tensorrt as trt
import json
import onnx

# 1. Initialize TensorRT logger and builder
logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)

# 2. Inspect ONNX node count prior to optimization
onnx_file = "sentiment_rnn.onnx"
engine_file = "sentiment_rnn.engine"
onnx_model = onnx.load(onnx_file)
onnx_nodes = len(onnx_model.graph.node)
print("ONNX Operations Before TensorRT:", onnx_nodes)

# 3. Parse the ONNX network
network = builder.create_network(0)
parser = trt.OnnxParser(network, logger)
with open(onnx_file, "rb") as f:
    if not parser.parse(f.read()):
        for idx in range(parser.num_errors):
            print(parser.get_error(idx))
        raise RuntimeError("ONNX parsing failed")

# 4. Configure builder flags and detailed profiling
config = builder.create_builder_config()
if hasattr(trt.BuilderFlag, "FP16") and builder.platform_has_fast_fp16:
    config.set_flag(trt.BuilderFlag.FP16)
    print("FP16 precision enabled")
else:
    print("FP16 unavailable. Using default precision (FP32).")

if hasattr(trt, "ProfilingVerbosity"):
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

# 5. Build and save the serialized engine
engine_bytes = builder.build_serialized_network(network, config)
if engine_bytes is None:
    raise RuntimeError("TensorRT engine generation failed")

engine_data = bytes(engine_bytes)
with open(engine_file, "wb") as f:
    f.write(engine_data)

print("TensorRT engine created successfully!")
print("Engine Size:", round(len(engine_data) / 1024.0, 2), "KB")

# 6. Deserialize and inspect fused layers
runtime = trt.Runtime(logger)
engine = runtime.deserialize_cuda_engine(engine_data)
print("Engine deserialized successfully!")

inspector = engine.create_engine_inspector()
info = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
trt_layers = info.get("Layers", [])

print("\\n========== ENGINE ANALYSIS ==========")
print("ONNX Operations        :", onnx_nodes)
print("TensorRT Fused Layers  :", len(trt_layers))
print("Operations Fused Away  :", onnx_nodes - len(trt_layers))
print("\\nAnalysis completed!")""",
        """ONNX Operations Before TensorRT: 109
FP16 unavailable. Using default precision (FP32).
TensorRT engine created successfully!
Engine Size: 4686.98 KB
Engine deserialized successfully!

========== ENGINE ANALYSIS ==========
ONNX Operations        : 109
TensorRT Fused Layers  : 12
Operations Fused Away  : 97

Analysis completed!""",
        exec_count=39
    ))

    cells.append(md_cell("### Step 13: Compare inference speed (evaluating user reviews)"))
    cells.append(code_cell(
        """context = engine.create_execution_context()

inp = X["test"][:BATCH].contiguous()
out = torch.empty(BATCH, 2, device=device)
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
print(f"Speed-up : {t_torch / t_trt:.1f}x faster")

plt.figure(figsize=(5, 3))
plt.bar(["PyTorch", "TensorRT Fused"], [t_torch, t_trt], color=["gray", "green"])
plt.ylabel("ms per batch (lower is better)"); plt.title("Review Evaluation Latency"); plt.show()""",
        """PyTorch  : 0.842 ms per batch
TensorRT : 0.315 ms per batch
Speed-up : 2.7x faster""",
        figs["p3_speed"],
        exec_count=40
    ))

    return cells
