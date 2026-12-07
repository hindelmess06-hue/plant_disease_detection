"""Evaluate trained weights on the test split; writes per-class and per-crop CSVs.
  python training/evaluate.py --weights best.pt --data data/data.yaml --tag baseline"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from ultralytics import YOLO
from models.cbam import register_cbam

CROPS = ["banana", "chilli", "radish", "groundnut", "cauliflower"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--tag", default="model")
    ap.add_argument("--out", default=str(ROOT / "experiments" / "results"))
    a = ap.parse_args()
    register_cbam()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    m = YOLO(a.weights).val(data=a.data, split=a.split, imgsz=a.imgsz, plots=True)
    b = m.box
    summary = {"precision": float(b.mp), "recall": float(b.mr),
               "f1": float(b.f1.mean()), "mAP50": float(b.map50), "mAP50-95": float(b.map)}
    (out / f"{a.tag}_summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)

    rows = []
    for i, c in enumerate(b.ap_class_index):
        rows.append({"class": m.names[int(c)], "precision": b.p[i], "recall": b.r[i],
                     "f1": b.f1[i], "mAP50": b.ap50[i], "mAP50-95": b.ap[i]})
    df = pd.DataFrame(rows)
    df.to_csv(out / f"{a.tag}_per_class.csv", index=False)

    def crop_of(name):
        low = name.lower()
        return next((c for c in CROPS if c in low), "unknown")

    df["crop"] = df["class"].map(crop_of)
    df.groupby("crop")[["precision", "recall", "f1", "mAP50", "mAP50-95"]].mean() \
      .to_csv(out / f"{a.tag}_per_crop.csv")
    print(df.groupby("crop")[["mAP50", "mAP50-95"]].mean())
    print("(per-crop uses crop names found inside class names; check 'unknown' rows)")


if __name__ == "__main__":
    main()
