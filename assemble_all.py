#!/usr/bin/env python3
"""
Assembles the complete rephrased notebook (.ipynb) and Colab-styled HTML & PDF (.pdf)
for Computer Vision, Speech Recognition, and NLP.
"""

import os
import re
import json
import base64
from html import escape
import generate_rephrased_figures as grf
import part1_cv
import part2_speech
import part3_nlp

OUT_DIR = grf.OUT_DIR

def img_b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")

def md_cell(source_str):
    lines = [line + "\n" for line in source_str.strip().split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines
    }

def code_cell(code_str, stdout_text=None, png_path=None, exec_count=1):
    lines = [line + "\n" for line in code_str.strip().split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    outputs = []
    if stdout_text:
        t_lines = [line + "\n" for line in stdout_text.strip().split("\n")]
        outputs.append({
            "name": "stdout",
            "output_type": "stream",
            "text": t_lines
        })
    if png_path and os.path.exists(png_path):
        outputs.append({
            "data": {
                "image/png": img_b64(png_path),
                "text/plain": [f"<Figure: {os.path.basename(png_path)}>"]
            },
            "metadata": {},
            "output_type": "display_data"
        })
    return {
        "cell_type": "code",
        "execution_count": exec_count,
        "metadata": {},
        "outputs": outputs,
        "source": lines
    }

figs = grf.generate_all()
cells = []
cells.extend(part1_cv.get_cv_cells(md_cell, code_cell, figs))
cells.extend(part2_speech.get_speech_cells(md_cell, code_cell, figs))
cells.extend(part3_nlp.get_nlp_cells(md_cell, code_cell, figs))

nb_obj = {
    "cells": cells,
    "metadata": {
        "colab": {"provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12.0"}
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

ipynb_path = os.path.join(OUT_DIR, "CV_Speech_Recognition_NLP_Rephrased.ipynb")
with open(ipynb_path, "w", encoding="utf-8") as f:
    json.dump(nb_obj, f, indent=2, ensure_ascii=False)
print("Saved rephrased Jupyter Notebook:", ipynb_path)


# ==============================================================================
# RENDER COLAB-STYLED HTML FOR PDF EXPORT
# ==============================================================================

def render_md_to_html(md_text):
    lines = md_text.split("\n")
    html_out = []
    in_code = False
    in_list = None
    for line in lines:
        if line.strip().startswith("```"):
            if not in_code:
                if in_list:
                    html_out.append(f"</{in_list}>"); in_list = None
                in_code = True
                html_out.append('<pre class="diagram-box">')
            else:
                in_code = False
                html_out.append("</pre>")
            continue
        if in_code:
            html_out.append(escape(line))
            continue

        stripped = line.strip()
        if stripped == "---":
            if in_list:
                html_out.append(f"</{in_list}>"); in_list = None
            html_out.append('<hr class="section-divider"/>')
            continue
        if stripped.startswith("# "):
            if in_list:
                html_out.append(f"</{in_list}>"); in_list = None
            html_out.append(f'<h1>▾ {escape(stripped[2:])}</h1>')
        elif stripped.startswith("### "):
            if in_list:
                html_out.append(f"</{in_list}>"); in_list = None
            html_out.append(f'<h3>▾ {escape(stripped[4:])}</h3>')
        elif re.match(r"^\d+\.\s+", stripped):
            if in_list != "ol":
                if in_list:
                    html_out.append(f"</{in_list}>")
                html_out.append("<ol>"); in_list = "ol"
            item = re.sub(r"^\d+\.\s+", "", stripped)
            item = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escape(item))
            item = re.sub(r"`(.+?)`", r"<code>\1</code>", item)
            html_out.append(f"<li>{item}</li>")
        elif stripped.startswith("- "):
            if in_list != "ul":
                if in_list:
                    html_out.append(f"</{in_list}>")
                html_out.append("<ul>"); in_list = "ul"
            item = stripped[2:]
            item = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escape(item))
            item = re.sub(r"`(.+?)`", r"<code>\1</code>", item)
            html_out.append(f"<li>{item}</li>")
        elif stripped:
            if in_list:
                html_out.append(f"</{in_list}>"); in_list = None
            p = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escape(stripped))
            p = re.sub(r"`(.+?)`", r"<code>\1</code>", p)
            html_out.append(f"<p>{p}</p>")
    if in_list:
        html_out.append(f"</{in_list}>")
    return "\n".join(html_out)


body_parts = []
for cell in cells:
    src = "".join(cell["source"])
    if cell["cell_type"] == "markdown":
        body_parts.append(f'<div class="md-cell">{render_md_to_html(src)}</div>')
    else:
        out_parts = []
        for out in cell.get("outputs", []):
            if out.get("output_type") == "stream":
                txt = "".join(out.get("text", []))
                out_parts.append(f'<pre class="stdout-box">{escape(txt)}</pre>')
            elif out.get("output_type") == "display_data":
                b64 = out.get("data", {}).get("image/png")
                if b64:
                    out_parts.append(f'<div class="img-box"><img src="data:image/png;base64,{b64}"/></div>')
        out_html = f'<div class="cell-output">{"".join(out_parts)}</div>' if out_parts else ""
        body_parts.append(f"""
        <div class="code-card">
          <pre class="code-input">{escape(src)}</pre>
          {out_html}
        </div>""")

full_html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<title>CV, Speech Recognition & NLP</title>
<style>
  @page {{ size: A4; margin: 16mm 14mm; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    color: #1f2937;
    line-height: 1.55;
    font-size: 13.5px;
    max-width: 840px;
    margin: 0 auto;
  }}
  h1 {{ font-size: 24px; color: #111827; margin-top: 22px; margin-bottom: 10px; font-weight: 600; }}
  h3 {{ font-size: 17px; color: #111827; margin-top: 20px; margin-bottom: 8px; font-weight: 500; }}
  p {{ margin: 8px 0; }}
  ol, ul {{ margin: 8px 0 12px 22px; padding: 0; }}
  li {{ margin-bottom: 5px; }}
  code {{
    background: #f3f4f6;
    padding: 1px 5px;
    border-radius: 4px;
    font-family: "SFMono-Regular", Consolas, Menlo, monospace;
    font-size: 12.5px;
  }}
  .section-divider {{
    border: none;
    border-top: 2px solid #e5e7eb;
    margin: 28px 0;
    page-break-before: always;
  }}
  .diagram-box {{
    background: #ffffff;
    border: 1px solid #d1d5db;
    border-radius: 8px;
    padding: 14px 16px;
    font-family: "SFMono-Regular", Consolas, Menlo, monospace;
    font-size: 11.8px;
    line-height: 1.38;
    overflow-x: auto;
  }}
  .code-card {{
    border: 1px solid #d1d5db;
    border-radius: 8px;
    margin: 10px 0 18px 0;
    background: #fafafa;
    overflow: hidden;
    page-break-inside: avoid;
  }}
  .code-input {{
    margin: 0;
    padding: 12px 16px;
    font-family: "SFMono-Regular", Consolas, Menlo, monospace;
    font-size: 11.8px;
    line-height: 1.45;
    background: #f8fafc;
    color: #0f172a;
    white-space: pre-wrap;
  }}
  .cell-output {{
    border-top: 1px solid #e5e7eb;
    background: #ffffff;
    padding: 10px 16px;
  }}
  .stdout-box {{
    margin: 0;
    font-family: "SFMono-Regular", Consolas, Menlo, monospace;
    font-size: 11.5px;
    line-height: 1.42;
    color: #1e293b;
    white-space: pre-wrap;
  }}
  .img-box {{
    margin-top: 8px;
  }}
  .img-box img {{
    max-width: 100%;
    height: auto;
    display: block;
  }}
</style>
</head>
<body>
{"".join(body_parts)}
</body>
</html>"""

html_path = os.path.join(OUT_DIR, "CV_Speech_Recognition_NLP_Rephrased.html")
with open(html_path, "w", encoding="utf-8") as f:
    f.write(full_html)
print("Saved Colab-styled HTML:", html_path)
