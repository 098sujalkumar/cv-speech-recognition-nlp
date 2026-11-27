#!/usr/bin/env python3
"""
Renders CV_Speech_Recognition_NLP_Rephrased.ipynb into a crisp, searchable, multi-page
vector PDF document (CV_Speech_Recognition_NLP_Rephrased.pdf) matching the Google Colab PDF layout.
"""

import os
import re
import json
import base64
import cv2
import numpy as np

OUT_DIR = "/Users/sujalkumar/CV_Speech_Recognition_NLP_Rephrased"
IPYNB_PATH = os.path.join(OUT_DIR, "CV_Speech_Recognition_NLP_Rephrased.ipynb")
PDF_PATH = os.path.join(OUT_DIR, "CV_Speech_Recognition_NLP_Rephrased.pdf")

PAGE_W = 595.28  # A4 width in pt
PAGE_H = 841.89  # A4 height in pt
MARGIN_X = 40.0
MARGIN_TOP = 44.0
MARGIN_BOT = 44.0
CONTENT_W = PAGE_W - 2 * MARGIN_X

def pdf_escape(txt):
    txt = txt.replace("$32\\times 32$", "32x32").replace("$32 = 2^5$", "32 = 2^5").replace("$\\times$", "x")
    txt = txt.replace("यह फिल्म बहुत शानदार है, मुझे बहुत पसंद आई।", "Yah film bahut shandar hai, mujhe bahut pasand aayi.")
    txt = txt.replace("कहानी बहुत उबाऊ थी और अभिनय बेकार था।", "Kahani bahut ubaau thi aur abhinay bekar tha.")
    # Replace non-latin1 unicode box-drawing characters with clean ASCII equivalents for standard Type1 PDF fonts
    repl = {
        "┌": "+", "┐": "+", "└": "+", "┘": "+", "├": "+", "┤": "+", "┬": "+", "┴": "+", "┼": "+",
        "─": "-", "│": "|", "▼": "v", "►": ">", "◄": "<", "→": "->", "←": "<-", "▾": "v",
        "×": "x", "—": "-", "–": "-", "•": "*", "·": "*",
        "é": "e", "è": "e", "ê": "e", "à": "a", "ù": "u", "ç": "c",
    }
    out = []
    for ch in txt:
        if ch in repl:
            out.append(repl[ch])
        elif ord(ch) < 128:
            out.append(ch)
        else:
            # Transliterate Hindi sample lines or other non-ASCII characters note
            out.append("")
    s = "".join(out)
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

def wrap_text(text, max_chars):
    words = text.split(" ")
    lines = []
    cur = ""
    for w in words:
        if not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= max_chars:
            cur += " " + w
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines or [""]


class VectorPDFBuilder:
    def __init__(self):
        self.pages = []      # list of command strings per page
        self.page_imgs = []  # list of [(img_name, jpg_bytes, w_px, h_px)] per page
        self.cur_cmds = []
        self.cur_imgs = []
        self.y = PAGE_H - MARGIN_TOP
        self.img_counter = 0

    def new_page(self):
        if self.cur_cmds or self.cur_imgs:
            self.pages.append("\n".join(self.cur_cmds))
            self.page_imgs.append(self.cur_imgs)
        self.cur_cmds = []
        self.cur_imgs = []
        self.y = PAGE_H - MARGIN_TOP

    def ensure_space(self, h_needed):
        if self.y - h_needed < MARGIN_BOT:
            self.new_page()

    def add_text_line(self, txt, font="F1", size=10.5, x=MARGIN_X, color=(0.12, 0.16, 0.22), leading=14.5):
        self.ensure_space(leading)
        r, g, b = color
        esc = pdf_escape(txt)
        self.cur_cmds.append(f"BT /{font} {size:.1f} Tf {r:.3f} {g:.3f} {b:.3f} rg {x:.2f} {self.y:.2f} Td ({esc}) Tj ET")
        self.y -= leading

    def add_box_block(self, lines, bg_rgb=(0.97, 0.98, 0.99), border_rgb=(0.82, 0.85, 0.88), font="F3", size=8.6, leading=11.8, pad=8.0):
        # Break into chunks if larger than a page
        max_lines_per_page = int((PAGE_H - MARGIN_TOP - MARGIN_BOT - 2 * pad) // leading)
        idx = 0
        while idx < len(lines):
            avail_lines = int((self.y - MARGIN_BOT - 2 * pad) // leading)
            if avail_lines < min(6, len(lines) - idx):
                self.new_page()
                avail_lines = max_lines_per_page
            chunk = lines[idx : idx + avail_lines]
            idx += len(chunk)
            box_h = len(chunk) * leading + 2 * pad
            bx = MARGIN_X
            by = self.y - box_h
            br, bg, bb = bg_rgb
            sr, sg, sb = border_rgb
            self.cur_cmds.append(f"q {br:.3f} {bg:.3f} {bb:.3f} rg {sr:.3f} {sg:.3f} {sb:.3f} RG 0.8 w {bx:.2f} {by:.2f} {CONTENT_W:.2f} {box_h:.2f} re B Q")
            ty = self.y - pad - size
            for ln in chunk:
                esc = pdf_escape(ln[:102])
                self.cur_cmds.append(f"BT /{font} {size:.1f} Tf 0.08 0.11 0.16 rg {bx + pad:.2f} {ty:.2f} Td ({esc}) Tj ET")
                ty -= leading
            self.y -= box_h + 6.0

    def add_png_base64(self, b64_str):
        raw = base64.b64decode(b64_str)
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return
        h_px, w_px = img.shape[:2]
        disp_w = min(CONTENT_W - 16.0, w_px * 0.58)
        disp_h = disp_w * (h_px / float(w_px))
        if disp_h > 250.0:
            disp_h = 250.0
            disp_w = disp_h * (w_px / float(h_px))
        self.ensure_space(disp_h + 14.0)
        self.img_counter += 1
        im_name = f"Im{self.img_counter}"
        _, jpg_buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
        jpg_bytes = jpg_buf.tobytes()
        self.cur_imgs.append((im_name, jpg_bytes, w_px, h_px))
        ix = MARGIN_X + 8.0
        iy = self.y - disp_h
        self.cur_cmds.append(f"q {disp_w:.2f} 0 0 {disp_h:.2f} {ix:.2f} {iy:.2f} cm /{im_name} Do Q")
        self.y -= disp_h + 12.0

    def save(self, filepath):
        if self.cur_cmds or self.cur_imgs:
            self.pages.append("\n".join(self.cur_cmds))
            self.page_imgs.append(self.cur_imgs)

        objects = []  # 1-indexed PDF objects

        def add_obj(content_bytes):
            objects.append(content_bytes)
            return len(objects)

        # Reserve 1: Catalog, 2: Pages, 3: Helvetica, 4: Helvetica-Bold, 5: Courier
        add_obj(b"")  # placeholder for Catalog (1)
        add_obj(b"")  # placeholder for Pages (2)
        f1_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
        f2_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")
        f3_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>")

        page_ids = []
        for p_cmds, p_imgs in zip(self.pages, self.page_imgs):
            xobj_entries = []
            for im_name, jpg_bytes, w_px, h_px in p_imgs:
                im_header = (
                    f"<< /Type /XObject /Subtype /Image /Width {w_px} /Height {h_px} "
                    f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length {len(jpg_bytes)} >>\nstream\n"
                ).encode("ascii")
                im_id = add_obj(im_header + jpg_bytes + b"\nendstream")
                xobj_entries.append(f"/{im_name} {im_id} 0 R")

            stream_bytes = p_cmds.encode("latin-1", errors="ignore")
            c_id = add_obj(f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii") + stream_bytes + b"\nendstream")
            xobj_dict = f"/XObject << {' '.join(xobj_entries)} >>" if xobj_entries else ""
            p_dict = (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_W:.2f} {PAGE_H:.2f}] "
                f"/Resources << /Font << /F1 {f1_id} 0 R /F2 {f2_id} 0 R /F3 {f3_id} 0 R >> {xobj_dict} >> "
                f"/Contents {c_id} 0 R >>"
            ).encode("ascii")
            p_id = add_obj(p_dict)
            page_ids.append(p_id)

        kids_str = " ".join(f"{pid} 0 R" for pid in page_ids)
        objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
        objects[1] = f"<< /Type /Pages /Kids [{kids_str}] /Count {len(page_ids)} >>".encode("ascii")

        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = [0]
        for idx, obj_bytes in enumerate(objects, start=1):
            offsets.append(len(out))
            out.extend(f"{idx} 0 obj\n".encode("ascii"))
            out.extend(obj_bytes)
            out.extend(b"\nendobj\n")

        xref_pos = len(out)
        out.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
        out.extend(
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
        )

        with open(filepath, "wb") as f:
            f.write(out)
        return len(page_ids)


with open(IPYNB_PATH, "r", encoding="utf-8") as f:
    nb = json.load(f)

pdf = VectorPDFBuilder()

for cell in nb["cells"]:
    src = "".join(cell["source"])
    if cell["cell_type"] == "markdown":
        lines = src.split("\n")
        in_diag = False
        diag_lines = []
        for line in lines:
            if line.strip().startswith("```"):
                if not in_diag:
                    in_diag = True
                    diag_lines = []
                else:
                    in_diag = False
                    pdf.add_box_block(diag_lines, bg_rgb=(1.0, 1.0, 1.0), border_rgb=(0.80, 0.84, 0.88), font="F3", size=8.4, leading=11.2, pad=8.0)
                continue
            if in_diag:
                diag_lines.append(line)
                continue

            s = line.strip()
            if s == "---":
                pdf.new_page()
                continue
            if not s:
                pdf.y -= 4.0
                continue
            if s.startswith("# "):
                pdf.y -= 6.0
                pdf.add_text_line("v  " + s[2:], font="F2", size=17.5, color=(0.06, 0.09, 0.16), leading=22.0)
            elif s.startswith("### "):
                pdf.y -= 5.0
                pdf.add_text_line("v  " + s[4:], font="F2", size=12.5, color=(0.08, 0.12, 0.20), leading=17.5)
            else:
                clean = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
                clean = re.sub(r"`(.+?)`", r"\1", clean)
                for wln in wrap_text(clean, 88):
                    pdf.add_text_line(wln, font="F1", size=10.0, color=(0.15, 0.20, 0.28), leading=14.0)
    else:
        code_lines = src.split("\n")
        pdf.add_box_block(code_lines, bg_rgb=(0.965, 0.975, 0.988), border_rgb=(0.82, 0.85, 0.89), font="F3", size=8.4, leading=11.4, pad=7.5)
        for out in cell.get("outputs", []):
            if out.get("output_type") == "stream":
                out_lines = "".join(out.get("text", [])).rstrip("\n").split("\n")
                pdf.add_box_block(out_lines, bg_rgb=(1.0, 1.0, 1.0), border_rgb=(0.88, 0.90, 0.92), font="F3", size=8.2, leading=11.0, pad=6.5)
            elif out.get("output_type") == "display_data":
                b64 = out.get("data", {}).get("image/png")
                if b64:
                    pdf.add_png_base64(b64)

num_pages = pdf.save(PDF_PATH)
print(f"Saved multi-page PDF ({num_pages} pages) to: {PDF_PATH}")
