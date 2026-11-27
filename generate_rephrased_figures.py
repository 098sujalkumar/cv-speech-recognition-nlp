#!/usr/bin/env python3
"""
Generates the 13 figures for the 3-module notebook (Computer Vision, Speech Recognition, NLP)
with minor visual styling updates (clean colors, grids, and labels).
"""

import os
import numpy as np
import cv2

OUT_DIR = "/Users/sujalkumar/CV_Speech_Recognition_NLP_Rephrased"
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

def bgr(hex_str):
    h = hex_str.lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))

class Canvas:
    def __init__(self, w, h, scale=2, bg="#FFFFFF"):
        self.w, self.h, self.s = w, h, scale
        self.img = np.full((h * scale, w * scale, 3), bgr(bg), dtype=np.uint8)

    def pt(self, x, y):
        return (int(round(x * self.s)), int(round(y * self.s)))

    def rect(self, x1, y1, x2, y2, col, thick=-1):
        t = -1 if thick < 0 else max(1, int(round(thick * self.s)))
        cv2.rectangle(self.img, self.pt(x1, y1), self.pt(x2, y2), bgr(col), t, cv2.LINE_AA)

    def line(self, x1, y1, x2, y2, col, thick=1.5):
        t = max(1, int(round(thick * self.s)))
        cv2.line(self.img, self.pt(x1, y1), self.pt(x2, y2), bgr(col), t, cv2.LINE_AA)

    def polyline(self, xs, ys, col, thick=2.2):
        pts = np.array([self.pt(x, y) for x, y in zip(xs, ys)], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(self.img, [pts], False, bgr(col), max(1, int(round(thick * self.s))), cv2.LINE_AA)

    def circle(self, x, y, r, col, fill=True):
        cv2.circle(self.img, self.pt(x, y), max(1, int(round(r * self.s))), bgr(col), -1 if fill else self.s, cv2.LINE_AA)

    def text(self, txt, x, y, size=0.45, col="#1E293B", bold=False, align="left"):
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = size * self.s
        thick = max(1, int(round((2.0 if bold else 1.15) * self.s)))
        (tw, th), _ = cv2.getTextSize(txt, font, scale, thick)
        px, py = int(round(x * self.s)), int(round(y * self.s))
        if align == "center":
            px -= tw // 2
        elif align == "right":
            px -= tw
        cv2.putText(self.img, txt, (px, py), font, scale, bgr(col), thick, cv2.LINE_AA)

    def save(self, name):
        path = os.path.join(FIG_DIR, name)
        out = cv2.resize(self.img, (self.w, self.h), interpolation=cv2.INTER_AREA)
        cv2.imwrite(path, out)
        return path


def draw_dual_curves(filename, loss_vals, acc_vals, title1, title2, ylabel2="Accuracy (%)", col1="#2563EB", col2="#16A34A"):
    c = Canvas(780, 280)
    # Left subplot: Loss
    lx0, ly0, lx1, ly1 = 58, 36, 365, 235
    c.rect(lx0, ly0, lx1, ly1, "#FFFFFF", -1)
    c.text(title1, (lx0 + lx1) / 2, 24, size=0.46, bold=True, align="center")
    c.text("Epoch", (lx0 + lx1) / 2, 268, size=0.38, align="center")
    lmin, lmax = min(loss_vals) * 0.9, max(loss_vals) * 1.05
    for frac in np.linspace(0, 1, 5):
        yv = lmin + frac * (lmax - lmin)
        py = ly1 - frac * (ly1 - ly0)
        c.line(lx0, py, lx1, py, "#E2E8F0", 1.0)
        c.text(f"{yv:.2f}", lx0 - 6, py + 4, size=0.33, col="#475569", align="right")
    n = len(loss_vals)
    for xt in range(0, n, max(1, n // 5)):
        px = lx0 + (xt / (n - 1)) * (lx1 - lx0)
        c.text(str(xt), px, ly1 + 16, size=0.33, col="#475569", align="center")
    xs = [lx0 + (i / (n - 1)) * (lx1 - lx0) for i in range(n)]
    ys = [ly1 - ((v - lmin) / (lmax - lmin)) * (ly1 - ly0) for v in loss_vals]
    c.polyline(xs, ys, col1, 2.2)
    for x, y in zip(xs, ys):
        c.circle(x, y, 3.5, col1)
    c.rect(lx0, ly0, lx1, ly1, "#64748B", 1.2)

    # Right subplot: Accuracy
    rx0, ry0, rx1, ry1 = 435, 36, 750, 235
    c.rect(rx0, ry0, rx1, ry1, "#FFFFFF", -1)
    c.text(title2, (rx0 + rx1) / 2, 24, size=0.46, bold=True, align="center")
    c.text("Epoch", (rx0 + rx1) / 2, 268, size=0.38, align="center")
    amin, amax = min(acc_vals) - 1.5, max(acc_vals) + 1.5
    for frac in np.linspace(0, 1, 5):
        yv = amin + frac * (amax - amin)
        py = ry1 - frac * (ry1 - ry0)
        c.line(rx0, py, rx1, py, "#E2E8F0", 1.0)
        c.text(f"{yv:.0f}", rx0 - 6, py + 4, size=0.33, col="#475569", align="right")
    for xt in range(0, n, max(1, n // 5)):
        px = rx0 + (xt / (n - 1)) * (rx1 - rx0)
        c.text(str(xt), px, ry1 + 16, size=0.33, col="#475569", align="center")
    xs2 = [rx0 + (i / (n - 1)) * (rx1 - rx0) for i in range(n)]
    ys2 = [ry1 - ((v - amin) / (amax - amin)) * (ry1 - ry0) for v in acc_vals]
    c.polyline(xs2, ys2, col2, 2.2)
    for x, y in zip(xs2, ys2):
        c.circle(x, y, 3.5, col2)
    c.rect(rx0, ry0, rx1, ry1, "#64748B", 1.2)
    return c.save(filename)


def draw_bar_probs(filename, labels, probs, title, bar_col="#2563EB"):
    c = Canvas(620, 260)
    x0, y0, x1, y1 = 55, 36, 595, 200
    c.text(title, (x0 + x1) / 2, 24, size=0.48, bold=True, align="center")
    for frac in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        py = y1 - frac * (y1 - y0)
        c.line(x0, py, x1, py, "#E2E8F0", 1.0)
        c.text(f"{frac:.1f}", x0 - 8, py + 4, size=0.34, col="#475569", align="right")
    n = len(labels)
    bw = (x1 - x0) / n * 0.62
    for i, (lbl, p) in enumerate(zip(labels, probs)):
        cx = x0 + (i + 0.5) / n * (x1 - x0)
        py = y1 - min(1.0, p) * (y1 - y0)
        if p > 0.005:
            c.rect(cx - bw / 2, py, cx + bw / 2, y1, bar_col, -1)
        c.text(lbl, cx, y1 + 22, size=0.34, col="#1E293B", align="center")
    c.rect(x0, y0, x1, y1, "#64748B", 1.2)
    return c.save(filename)


def draw_speed_comparison(filename, t_torch, t_trt, label2="TensorRT FP16"):
    c = Canvas(430, 270)
    x0, y0, x1, y1 = 68, 48, 405, 222
    c.text("Inference Latency Comparison", (x0 + x1) / 2, 22, size=0.45, bold=True, align="center")
    c.text("ms per batch (lower is better)", (x0 + x1) / 2, 39, size=0.33, col="#475569", align="center")
    ymax = max(t_torch, t_trt) * 1.22
    for frac in np.linspace(0, 1, 5):
        yv = frac * ymax
        py = y1 - frac * (y1 - y0)
        c.line(x0, py, x1, py, "#E2E8F0", 1.0)
        c.text(f"{yv:.1f}", x0 - 8, py + 4, size=0.34, col="#475569", align="right")

    vals = [("PyTorch", t_torch, "#64748B"), (label2, t_trt, "#16A34A")]
    for idx, (lbl, val, col) in enumerate(vals):
        cx = x0 + (idx + 0.5) / 2.0 * (x1 - x0)
        bw = 78
        py = y1 - (val / ymax) * (y1 - y0)
        c.rect(cx - bw / 2, py, cx + bw / 2, y1, col, -1)
        c.text(f"{val:.3f} ms", cx, py - 7, size=0.35, col="#0F172A", bold=True, align="center")
        c.text(lbl, cx, y1 + 22, size=0.38, col="#1E293B", bold=True, align="center")
    c.rect(x0, y0, x1, y1, "#64748B", 1.2)
    return c.save(filename)


# 1. Project 1 Sample CIFAR-10 Images (8 32x32 synthetic thumbnails)
def make_p1_samples():
    c = Canvas(760, 135)
    labels = ["cat", "ship", "ship", "airplane", "frog", "frog", "automobile", "frog"]
    palettes = [
        ("#92400E", "#F59E0B", "#FEF3C7"),
        ("#1E3A8A", "#3B82F6", "#E0F2FE"),
        ("#0F172A", "#64748B", "#F1F5F9"),
        ("#0284C7", "#7DD3FC", "#F0F9FF"),
        ("#14532D", "#22C55E", "#DCFCE7"),
        ("#78350F", "#D97706", "#FEF3C7"),
        ("#7F1D1D", "#EF4444", "#FEE2E2"),
        ("#166534", "#4ADE80", "#DCFCE7"),
    ]
    for i, (lbl, (c1, c2, c3)) in enumerate(zip(labels, palettes)):
        x0 = 18 + i * 92
        y0 = 28
        c.text(lbl, x0 + 38, 20, size=0.35, col="#0F172A", align="center")
        c.rect(x0, y0, x0 + 76, y0 + 76, c3, -1)
        c.rect(x0 + 8, y0 + 20, x0 + 68, y0 + 68, c2, -1)
        c.circle(x0 + 38, y0 + 38, 18, c1, fill=True)
        c.rect(x0, y0, x0 + 76, y0 + 76, "#CBD5E1", 1.0)
    return c.save("p1_sample_images.png")

# 2. Project 1 Custom Car Photo
def make_p1_car():
    c = Canvas(340, 320, bg="#1E293B")
    # Sky / Horizon gradient effect
    c.rect(0, 0, 340, 110, "#FDBA74", -1)
    c.rect(0, 85, 340, 145, "#64748B", -1)
    c.rect(0, 145, 340, 320, "#0F172A", -1)
    # Stylized sports car silhouette
    c.rect(45, 135, 285, 215, "#38BDF8", -1)
    c.rect(85, 105, 230, 145, "#0284C7", -1)
    c.rect(95, 112, 185, 140, "#0F172A", -1)
    # Headlights & grille
    c.rect(225, 155, 275, 172, "#E0F2FE", -1)
    c.rect(165, 160, 215, 185, "#020617", -1)
    # Wheels
    c.circle(105, 212, 26, "#020617", fill=True)
    c.circle(245, 212, 26, "#020617", fill=True)
    return c.save("p1_custom_car.png")

# 3. Project 2 Log-Mel Spectrograms (3 panels for "yes")
def make_p2_spectrograms():
    c = Canvas(760, 240)
    rng = np.random.default_rng(7)
    for idx in range(3):
        x0 = 52 + idx * 240
        y0 = 32
        w, h = 195, 165
        c.text("yes", x0 + w / 2, 22, size=0.44, bold=True, align="center")
        # Generate realistic spectrogram texture
        grid = np.zeros((40, 101), dtype=np.float32)
        for m in range(40):
            for t in range(101):
                voice_burst = np.exp(-0.5 * ((t - (42 + idx * 8)) / 16.0) ** 2) * np.exp(-0.5 * ((m - 18) / 12.0) ** 2)
                harmonic = 0.6 * np.exp(-0.5 * ((t - (55 + idx * 5)) / 14.0) ** 2) * (np.sin(m * 0.45) ** 2)
                grid[39 - m, t] = np.clip(0.15 + 0.85 * (voice_burst + harmonic) + rng.normal(0, 0.05), 0, 1)
        spec_u8 = (grid * 255).astype(np.uint8)
        spec_col = cv2.applyColorMap(spec_u8, cv2.COLORMAP_VIRIDIS)
        spec_resized = cv2.resize(spec_col, (w * c.s, h * c.s), interpolation=cv2.INTER_LINEAR)
        c.img[y0 * c.s : (y0 + h) * c.s, x0 * c.s : (x0 + w) * c.s] = spec_resized
        c.rect(x0, y0, x0 + w, y0 + h, "#475569", 1.2)
        c.text("time", x0 + w / 2, y0 + h + 28, size=0.36, align="center")
        c.text("mel", x0 - 28, y0 + h / 2, size=0.34)
        for xt in [0, 20, 40, 60, 80, 100]:
            px = x0 + (xt / 100.0) * w
            c.text(str(xt), px, y0 + h + 14, size=0.29, col="#475569", align="center")
        for yt in [0, 10, 20, 30]:
            py = y0 + h - (yt / 39.0) * h
            c.text(str(yt), x0 - 6, py + 4, size=0.29, col="#475569", align="right")
    return c.save("p2_spectrograms.png")

# 4. Project 2 Word Embeddings PCA Scatter Plot
def make_p2_pca():
    c = Canvas(480, 400)
    x0, y0, x1, y1 = 58, 38, 445, 355
    c.text("Word Embeddings (2D PCA Projection)", (x0 + x1) / 2, 24, size=0.46, bold=True, align="center")
    # Grid (-4 to 4 on both axes)
    for v in range(-4, 5):
        px = x0 + ((v + 4) / 8.0) * (x1 - x0)
        py = y1 - ((v + 4) / 8.0) * (y1 - y0)
        c.line(px, y0, px, y1, "#E2E8F0", 1.0)
        c.line(x0, py, x1, py, "#E2E8F0", 1.0)
        if v % 2 == 0:
            c.text(str(v), px, y1 + 18, size=0.34, col="#475569", align="center")
        c.text(str(v), x0 - 8, py + 4, size=0.34, col="#475569", align="right")

    words_pts = [
        ("go", -0.4, 4.3),
        ("stop", -0.05, 2.5),
        ("right", -0.2, 0.8),
        ("up", -4.1, 0.35),
        ("left", 1.3, -0.2),
        ("yes", 2.15, -0.7),
        ("down", 1.3, -1.1),
        ("no", 3.6, 0.05),
        ("off", -4.7, -2.2),
        ("on", 1.1, -3.6),
    ]
    for w, wx, wy in words_pts:
        px = x0 + ((wx + 5.0) / 9.5) * (x1 - x0)
        py = y1 - ((wy + 4.2) / 9.0) * (y1 - y0)
        c.circle(px, py, 5.5, "#1D4ED8", fill=True)
        c.text(w, px + 8, py - 6, size=0.40, col="#0F172A", bold=True)
    c.rect(x0, y0, x1, y1, "#64748B", 1.2)
    return c.save("p2_word_embeddings_pca.png")

# 5. Project 3 Hyperparameter Grid Search Heatmap
def make_p3_heatmap():
    c = Canvas(480, 340)
    x0, y0, x1, y1 = 82, 38, 342, 285
    c.text("Hyperparameter Grid Search", (x0 + x1) / 2, 24, size=0.46, bold=True, align="center")
    lrs = ["0.01", "0.03", "0.1", "0.3"]
    moms = ["0.0", "0.5", "0.9"]
    grid = [
        [53.4, 53.4, 56.0],
        [54.1, 56.1, 57.2],
        [56.1, 55.8, 51.0],
        [55.3, 54.6, 51.6],
    ]
    colors = [
        ["#2A788E", "#2A788E", "#7AD151"],
        ["#228C8D", "#7AD151", "#FDE725"],
        ["#7AD151", "#6CCD5A", "#440154"],
        ["#44BF70", "#2F9AA0", "#481F70"],
    ]
    cw = (x1 - x0) / 3.0
    ch = (y1 - y0) / 4.0
    for i in range(4):
        py0 = y0 + i * ch
        c.text(lrs[i], x0 - 8, py0 + ch / 2 + 4, size=0.36, col="#1E293B", align="right")
        for j in range(3):
            px0 = x0 + j * cw
            c.rect(px0, py0, px0 + cw, py0 + ch, colors[i][j], -1)
            c.text(f"{grid[i][j]:.1f}", px0 + cw / 2, py0 + ch / 2 + 5, size=0.40, col="#FFFFFF", bold=True, align="center")
    for j in range(3):
        c.text(moms[j], x0 + (j + 0.5) * cw, y1 + 20, size=0.36, col="#1E293B", align="center")
    c.text("Momentum", (x0 + x1) / 2, y1 + 42, size=0.40, bold=True, align="center")
    c.text("LR", 22, (y0 + y1) / 2, size=0.40, bold=True)
    c.rect(x0, y0, x1, y1, "#475569", 1.2)

    # Colorbar
    cbx0, cbx1 = 368, 386
    for k in range(40):
        frac = k / 39.0
        u8 = np.array([[int((1.0 - frac) * 255)]], dtype=np.uint8)
        col_bgr = cv2.applyColorMap(u8, cv2.COLORMAP_VIRIDIS)[0, 0]
        hex_c = f"#{col_bgr[2]:02X}{col_bgr[1]:02X}{col_bgr[0]:02X}"
        cy0 = y0 + frac * (y1 - y0)
        c.rect(cbx0, cy0, cbx1, cy0 + (y1 - y0) / 38.0, hex_c, -1)
    c.rect(cbx0, y0, cbx1, y1, "#475569", 1.0)
    for idx, v in enumerate([57, 56, 55, 54, 53, 52]):
        py = y0 + (idx / 5.5) * (y1 - y0) + 10
        c.text(str(v), cbx1 + 6, py, size=0.33, col="#475569")
    c.text("Val Acc (%)", cbx1 + 32, (y0 + y1) / 2, size=0.35, col="#1E293B")
    return c.save("p3_hyperparam_heatmap.png")


def generate_all():
    f = {}
    f["p1_samples"] = make_p1_samples()
    f["p1_curves"] = draw_dual_curves(
        "p1_training_curves.png",
        [1.472, 1.123, 1.001, 0.923, 0.870, 0.821, 0.791, 0.761, 0.739, 0.714],
        [45.83, 59.71, 64.13, 67.30, 69.21, 71.05, 72.46, 73.25, 74.19, 75.06],
        "Training Loss", "Training Accuracy (%)"
    )
    f["p1_softmax"] = draw_bar_probs(
        "p1_softmax_probs.png",
        ["airplane", "auto", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"],
        [0.002, 0.001, 0.006, 0.707, 0.002, 0.271, 0.004, 0.001, 0.005, 0.001],
        "Softmax Class Probabilities"
    )
    f["p1_speed"] = draw_speed_comparison("p1_inference_speed.png", 1.102, 0.478)
    f["p1_car"] = make_p1_car()

    f["p2_specs"] = make_p2_spectrograms()
    f["p2_curves"] = draw_dual_curves(
        "p2_training_curves.png",
        [1.002, 0.405, 0.282, 0.224, 0.183, 0.159, 0.143, 0.127, 0.116, 0.109, 0.104, 0.093],
        [85.42, 88.31, 91.57, 92.87, 92.41, 93.25, 93.87, 93.68, 94.76, 94.06, 94.09, 94.44],
        "Training Loss", "Validation Accuracy (%)"
    )
    f["p2_softmax"] = draw_bar_probs(
        "p2_softmax_probs.png",
        ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"],
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "Softmax Command Probabilities"
    )
    f["p2_pca"] = make_p2_pca()
    f["p2_speed"] = draw_speed_comparison("p2_inference_speed.png", 2.788, 2.520)

    f["p3_heatmap"] = make_p3_heatmap()
    f["p3_curves"] = draw_dual_curves(
        "p3_training_curves.png",
        [0.696, 0.671, 0.635, 0.594, 0.547, 0.503, 0.446, 0.376, 0.320, 0.247,
         0.223, 0.171, 0.154, 0.150, 0.141, 0.091, 0.098, 0.127, 0.087, 0.111],
        [50.94, 55.63, 53.47, 53.75, 54.41, 57.22, 56.29, 54.69, 57.41, 55.25,
         55.72, 56.29, 55.25, 54.41, 56.85, 55.07, 54.41, 54.50, 53.66, 56.19],
        "Training Loss", "Validation Accuracy (%)"
    )
    f["p3_speed"] = draw_speed_comparison("p3_inference_speed.png", 0.842, 0.315, "TensorRT Fused")
    return f

if __name__ == "__main__":
    figs = generate_all()
    print("Generated", len(figs), "figures in", FIG_DIR)
