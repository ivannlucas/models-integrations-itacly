"""Regenerate the a07 golden `expected` with the AI team's own predictor and library versions.

Run from the repo root with the Python of the ml7 image environment (ultralytics 8.4.6, torch 2.5.1,
Python 3.10: what notebooks/evaluation.ipynb of the delivery shows):

    deployment/images/model_env.sh ml7_cereals_grain_pest_detection
    .venvs/ml7_cereals_grain_pest_detection/bin/python \
        outputs/a07/datos_prueba/regenerar_expected_equipo.py "$PWD" outputs/a07/datos_prueba/expected_equipo.json

Needs inbox/a07/codigo (not committed). Model call = src/predict/predictor.py of the delivery:
load_model() (models/artifacts/best.pt) and model.predict(<image path>, conf=eval.conf,
imgsz=model.img_size), on CPU. Images: the 23 golden inputs of predict_inline_<id>.json. Class ids
decoded with config.yaml valid_classes (cf=0, sz=1, rd=2, tc=3, os=4: the training order, manifest
known_issues) and aggregated with the manifest rule: prediction = species with most detections (tie:
larger sum of confidences), confidence = max confidence of that species (4 decimals).
"""
import base64
import json
import os
import pathlib
import sys
import tempfile
from collections import Counter, defaultdict

REPO = pathlib.Path(sys.argv[1]).resolve()
OUT = pathlib.Path(sys.argv[2]).resolve()
CODE = REPO / "inbox/a07/codigo"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("YOLO_CONFIG_DIR", tempfile.mkdtemp(prefix="ml7_yolo_cfg_"))

# best.pt was saved on Windows: ultralytics 8.4.6 cannot rebuild its WindowsPath values on Linux
# (8.4.17+ maps them itself). Same mapping as the plugin's model_loader; training metadata only.
pathlib.WindowsPath = pathlib.PosixPath  # type: ignore[misc]

import yaml  # noqa: E402  pylint: disable=wrong-import-position

os.chdir(CODE)
sys.path.insert(0, str(CODE))
from src.predict.predictor import load_model  # noqa: E402  pylint: disable=wrong-import-position,import-error

import torch  # noqa: E402  pylint: disable=wrong-import-position
import ultralytics  # noqa: E402  pylint: disable=wrong-import-position

cfg = yaml.safe_load((CODE / "config/config.yaml").read_text(encoding="utf-8"))
classes = cfg["valid_classes"]
conf, imgsz = cfg["eval"]["conf"], cfg["model"]["img_size"]
manifest = yaml.safe_load((REPO / "inbox/a07/manifest.yaml").read_text(encoding="utf-8"))
model = load_model(config_path=pathlib.Path("config/config.yaml"))

result = {
    "environment": {"python": sys.version.split()[0], "ultralytics": ultralytics.__version__,
                    "torch": torch.__version__, "device": "cpu", "conf": conf, "imgsz": imgsz,
                    "predictor": "inbox/a07/codigo/src/predict/predictor.py::load_model + model.predict"},
    "cases": {},
}
tmp = pathlib.Path(tempfile.mkdtemp(prefix="ml7_golden_"))
for case in manifest["golden_cases"]["cases"]:
    payload = json.loads((REPO / f"outputs/a07/datos_prueba/predict_inline_{case['id']}.json").read_text())
    feats = payload.get("features", payload)
    img = tmp / pathlib.Path(case["input"]["image"]).name
    img.write_bytes(base64.b64decode(feats["image_base64"].split(",")[-1]))
    res = model.predict(str(img), verbose=False, device="cpu", conf=conf, imgsz=imgsz)[0]
    dets = [(classes[int(c)], float(s)) for c, s in zip(res.boxes.cls.tolist(), res.boxes.conf.tolist())]
    counts = Counter(sp for sp, _ in dets)
    sums, best = defaultdict(float), defaultdict(float)
    for sp, s in dets:
        sums[sp] += s
        best[sp] = max(best[sp], s)
    if dets:
        dominant = max(counts, key=lambda sp: (counts[sp], sums[sp]))
        expected = {"prediction": dominant, "confidence": round(best[dominant], 4),
                    "total_detections": len(dets), "species_counts": dict(counts)}
    else:
        expected = {"prediction": "none", "confidence": 0.0, "total_detections": 0, "species_counts": {}}  # plugin convention
    result["cases"][case["id"]] = {
        "expected": expected,
        "detections": [{"species": sp, "confidence": round(s, 4)} for sp, s in dets],
        "previous_expected": case["expected"],
    }
    print(case["id"], expected, "| antes:", case["expected"], flush=True)
OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
