"""Leave-one-crop-out generalization experiment (crop-agnostic 'diseased region' detector).

All disease classes are merged into ONE class ('disease'); 'healthy' boxes are dropped.
For each held-out crop: train on the other crops, test on every image of the held-out crop.
  python experiments/cross_crop.py --data-dir data --epochs 30
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import torch
import yaml
from ultralytics import YOLO


def build(data_dir: Path, hold: str, out: Path):
    man = pd.read_csv(data_dir / "manifest.csv")
    names = yaml.safe_load((data_dir / "data.yaml").read_text())["names"]
    healthy = {int(i) for i, n in names.items() if "healthy" in str(n).lower()}
    if out.exists():
        shutil.rmtree(out)
    for s in ("train", "val", "test"):
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)
    for _, r in man.iterrows():
        if r.crop == hold:
            dst_split = "test"
        elif r.split in ("train", "val"):
            dst_split = r.split
        else:
            continue
        src_img = (data_dir / "images" / r.split / r.file).resolve()
        os.symlink(src_img, out / "images" / dst_split / r.file)
        lab = data_dir / "labels" / r.split / (Path(r.file).stem + ".txt")
        lines = []
        for line in lab.read_text().splitlines():
            f = line.split()
            if len(f) == 5 and int(float(f[0])) not in healthy:
                lines.append("0 " + " ".join(f[1:]))
        (out / "labels" / dst_split / (Path(r.file).stem + ".txt")).write_text("\n".join(lines))
    (out / "data.yaml").write_text(yaml.safe_dump(
        {"path": str(out.resolve()), "train": "images/train", "val": "images/val",
         "test": "images/test", "names": {0: "disease"}}, sort_keys=False))
    return out / "data.yaml"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--crops", nargs="*", default=["banana", "chilli", "radish", "groundnut", "cauliflower"])
    ap.add_argument("--work", type=Path, default=Path("cross_crop_work"))
    a = ap.parse_args()
    dev = 0 if torch.cuda.is_available() else "cpu"
    rows = []
    for crop in a.crops:
        yml = build(a.data_dir, crop, a.work / f"hold_{crop}")
        model = YOLO("yolov8n.pt")
        model.train(data=str(yml), epochs=a.epochs, batch=a.batch, imgsz=640, device=dev,
                    project=str(ROOT / "experiments" / "runs"), name=f"cross_{crop}",
                    exist_ok=True, patience=10, workers=2, seed=0)
        m = model.val(data=str(yml), split="test", imgsz=640)
        rows.append({"held_out_crop": crop, "precision": m.box.mp, "recall": m.box.mr,
                     "mAP50": m.box.map50, "mAP50-95": m.box.map})
        print(rows[-1])
    res = ROOT / "experiments" / "results"
    res.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(res / "cross_crop.csv", index=False)


if __name__ == "__main__":
    main()
