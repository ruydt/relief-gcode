#!/usr/bin/env python3
"""
Relief G-code tester - local web UI
===================================
Wraps relief_gcode.py in a small Flask app.

    pip install flask numpy scipy pillow matplotlib
    python3 app.py
    open http://127.0.0.1:5050

Everything runs locally; nothing is uploaded anywhere.
"""

import io
import os
import base64
import tempfile
import traceback

import numpy as np
from flask import Flask, request, jsonify, send_file, Response

import relief_gcode as R

app = Flask(__name__)

# keep the most recent result in memory so /download and /preview can serve it
_LAST = {"gcode": None, "tip": None, "cfg": None}


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _save_upload(file_storage):
    """Save an uploaded image to a temp file, return its path (or '')."""
    if file_storage is None or file_storage.filename == "":
        return ""
    suffix = os.path.splitext(file_storage.filename)[1] or ".png"
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    file_storage.save(path)
    return path


def _cfg_from_form(form, files):
    """Build the generator config dict from posted form fields."""
    cfg = R.default_config()

    depth_path = _save_upload(files.get("depth_map"))
    fine_path = _save_upload(files.get("fine_detail"))
    if not depth_path:
        raise ValueError("A depth-map image is required.")
    cfg["depth_map"] = depth_path
    cfg["fine_detail"] = fine_path  # "" if none

    def num(name, cast=float):
        v = form.get(name, "").strip().replace(",", ".")
        return cast(v) if v != "" else R.default_config()[name]

    cfg["mode"]            = form.get("mode", "single")
    cfg["origin"]          = form.get("origin", "center")
    cfg["coolant"]         = form.get("coolant") == "on"
    cfg["invert_depth"]    = form.get("invert_depth") == "on"

    cfg["size_x"]          = num("size_x")
    cfg["depth"]           = num("depth")
    cfg["tool_dia"]        = num("tool_dia")
    cfg["safe_z"]          = num("safe_z")
    cfg["spindle"]         = num("spindle", lambda s: int(float(s)))
    cfg["plunge_feed"]     = num("plunge_feed", lambda s: int(float(s)))
    cfg["max_plunge_drop"] = num("max_plunge_drop")
    cfg["fine_strength"]   = num("fine_strength")
    cfg["grid"]            = num("grid", lambda s: int(float(s)))

    cfg["finish_stepover"] = num("finish_stepover")
    cfg["finish_feed"]     = num("finish_feed", lambda s: int(float(s)))
    cfg["finish_chord"]    = num("finish_chord")

    cfg["rough_stepdown"]  = num("rough_stepdown")
    cfg["rough_stepover"]  = num("rough_stepover")
    cfg["rough_skin"]      = num("rough_skin")
    cfg["rough_feed"]      = num("rough_feed", lambda s: int(float(s)))
    cfg["rough_chord"]     = num("rough_chord")
    return cfg


def _verdict(report, cfg):
    """Turn the verify() report into a pass/fail verdict for the UI."""
    problems = []
    if report["gouges"] > 0:
        problems.append(f"{report['gouges']} gouge moves (cuts below the surface)")
    if report["unsafe_rapids"] > 0:
        problems.append(f"{report['unsafe_rapids']} rapid moves below safe height")
    if report["worst_diagonal_dive"] > cfg["max_plunge_drop"] + 1e-6:
        problems.append(
            f"diagonal dive {report['worst_diagonal_dive']} mm exceeds the "
            f"{cfg['max_plunge_drop']} mm limit")
    # sanity: the deepest cut should be near -depth. If it's barely scratching,
    # the depth map is probably inverted (subject white on black background).
    if abs(report["minZ"]) < cfg["depth"] * 0.25:
        problems.append(
            f"carve only reaches {report['minZ']} mm but depth is set to "
            f"-{cfg['depth']} mm - the depth map looks inverted. "
            f"Tick 'Invert depth map' and regenerate.")
    return ("safe" if not problems else "fail"), problems


# ----------------------------------------------------------------------------
# routes
# ----------------------------------------------------------------------------
@app.route("/")
def index():
    return Response(INDEX_HTML, mimetype="text/html")


@app.route("/generate", methods=["POST"])
def generate():
    try:
        cfg = _cfg_from_form(request.form, request.files)
        gcode, tip = R.generate(cfg)
        report = R.verify(gcode, tip, cfg)
        verdict, problems = _verdict(report, cfg)

        _LAST.update(gcode=gcode, tip=tip, cfg=cfg)

        est_min = None
        # rough time estimate at the machine's likely feed (use finish feed)
        if cfg["finish_feed"]:
            est_min = round(report["cut_length_m"] * 1000 / cfg["finish_feed"], 1)

        return jsonify(
            ok=True,
            verdict=verdict,
            problems=problems,
            report=report,
            est_min=est_min,
            lines=gcode.count("\n"),
            size_kb=round(len(gcode) / 1024, 1),
        )
    except Exception as e:
        traceback.print_exc()
        return jsonify(ok=False, error=str(e)), 400


@app.route("/preview.png")
def preview():
    """Hillshaded preview of what the ball will carve."""
    if _LAST["tip"] is None:
        return "no result yet", 404
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource

    tip = _LAST["tip"]
    ls = LightSource(azdeg=315, altdeg=50)
    shaded = ls.shade(tip, cmap=plt.cm.gray, vert_exag=2.5, blend_mode="soft")
    fig, ax = plt.subplots(figsize=(6, 6), dpi=110)
    ax.imshow(shaded)
    ax.axis("off")
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    return send_file(buf, mimetype="image/png")


@app.route("/download.nc")
def download():
    if _LAST["gcode"] is None:
        return "no result yet", 404
    name = request.args.get("name", "relief").strip() or "relief"
    if not name.endswith(".nc"):
        name += ".nc"
    buf = io.BytesIO(_LAST["gcode"].encode())
    return send_file(buf, mimetype="text/plain",
                     as_attachment=True, download_name=name)


# ----------------------------------------------------------------------------
# the page (single inlined HTML string; design lives in INDEX_HTML below)
# ----------------------------------------------------------------------------
INDEX_HTML = open(os.path.join(os.path.dirname(__file__), "index.html")).read() \
    if os.path.exists(os.path.join(os.path.dirname(__file__), "index.html")) else "index.html missing"


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=True)