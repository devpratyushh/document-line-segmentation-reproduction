import json
from pathlib import Path

import cv2
from flask import Flask, render_template, request

from demo.preview import run_preview
from src.degrade import LEVELS
from src.segment import METHODS

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 14 * 1024 * 1024
cv2.setNumThreads(1)


@app.route("/", methods=["GET", "POST"])
def home():
    method = request.form.get("method", "adaptive")
    degradation = request.form.get("degradation", "clean")
    pictures, issue, performed = [], None, None
    if request.method == "POST":
        try:
            level = int(request.form.get("level", "1"))
            if request.form.get("example"):
                sources = sorted(Path("data/processed/transkribus").glob("*.image.png"))
                if not sources:
                    raise ValueError("The British Library example is unavailable locally. Upload a page.")
                blob = sources[0].read_bytes()
            else:
                upload = request.files.get("image")
                if not upload or not upload.filename:
                    raise ValueError("Choose a document image.")
                blob = upload.read()
            result = run_preview(blob, method, degradation, level)
            pictures = result["pictures"]
            performed = (f"{result['groups']} groups · {result['ms']:.1f} ms · "
                         f"{result['width']} × {result['height']} px")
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
