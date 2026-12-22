import base64
import json
from pathlib import Path
from time import perf_counter

import cv2
from flask import Flask, render_template, request
import numpy as np

from src.degrade import LEVELS, degrade
from src.segment import METHODS, segment

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 14 * 1024 * 1024
cv2.setNumThreads(1)


def as_png(image):
    scale = min(1, 1200/max(image.shape[:2]))
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    encoded = cv2.imencode(".png", image)[1]
    return "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")


def displays(image, labels, ink, region, profiles, bounds):
    source = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    strips = source.copy()
    profile_image = np.full_like(source, 250)
    x0, y0 = region[1].start, region[0].start
    for x, profile in profiles:
        left = x0 + x
        end = y0 + len(profile) - 1
        cv2.line(strips, (left, y0), (left, end), (130, 80, 20), 2)
        cv2.line(profile_image, (left, y0), (left, end), (210, 205, 194), 1)
        scale = max(1, image.shape[1]//32) / max(1, profile.max())
        points = np.column_stack((left+profile*scale, y0+np.arange(len(profile)))).astype(np.int32)
        cv2.polylines(profile_image, [points], False, (130, 80, 20), 2, cv2.LINE_AA)
    for x, end_x, y, end_y in bounds:
        cv2.rectangle(strips, (x0+x, y0+y), (x0+end_x-1, y0+end_y-1), (60, 95, 177), 1)
    palette = np.random.default_rng(22).integers(30, 185, (int(labels.max())+1, 3), dtype=np.uint8)
    palette[0] = 255
    return [
        ("Algorithm input", as_png(image)),
        ("Binarised ink", as_png((1-ink)*255)),
        ("Strips and local bounds", as_png(strips)),
        ("Horizontal projection profiles", as_png(profile_image)),
        ("Extracted line labels", as_png(palette[labels])),
    ]


@app.route("/", methods=["GET", "POST"])
def home():
    method = request.form.get("method", "adaptive")
    degradation = request.form.get("degradation", "clean")
    pictures, issue, performed = [], None, None
    if request.method == "POST":
        try:
            if method not in METHODS or degradation not in ("clean", *LEVELS):
                raise ValueError("Select a listed algorithm and degradation.")
            level = int(request.form.get("level", "1"))
            if level not in (1, 2, 3):
                raise ValueError("Select a severity from 1 to 3.")
            if request.form.get("example"):
                sources = sorted(Path("data/processed/transkribus").glob("*.image.png"))
                if not sources:
                    raise ValueError("The British Library example is unavailable locally. Upload a page.")
                original = cv2.imread(str(sources[0]), cv2.IMREAD_GRAYSCALE)
            else:
                upload = request.files.get("image")
                if not upload or not upload.filename:
                    raise ValueError("Choose a document image.")
                blob = np.frombuffer(upload.read(), np.uint8)
                original = cv2.imdecode(blob, cv2.IMREAD_GRAYSCALE) if blob.size else None
            if original is None:
                raise ValueError("Choose a readable PNG, JPEG, BMP or TIFF image.")
            scale = min(1, 1800/max(original.shape))
            image = cv2.resize(original, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else original
            changed, _ = degrade(image, None, degradation, level, 207710)
            start = perf_counter()
            labels, ink, region, profiles, bounds = segment(changed, method)
            elapsed = (perf_counter()-start)*1000
            pictures = displays(changed, labels, ink, region, profiles, bounds)
            if degradation != "clean":
                pictures.insert(0, ("Original upload", as_png(original)))
            performed = f"{np.count_nonzero(np.unique(labels))} groups · {elapsed:.1f} ms · {image.shape[1]} × {image.shape[0]} px"
        except (ValueError, cv2.error) as exc:
            issue = str(exc)
    metrics_file = Path("results/metrics.json")
    rows = json.loads(metrics_file.read_text()) if metrics_file.is_file() else []
    rows = [r for r in rows if r["suite"] == "clean" and r["method"] in METHODS[:5]]
    return render_template("index.html", pictures=pictures, issue=issue, performed=performed,
                           methods=METHODS, levels=LEVELS, method=method, degradation=degradation,
                           metrics=rows, example=any(Path("data/processed/transkribus").glob("*.image.png")))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
