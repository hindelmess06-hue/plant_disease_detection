"""Inspect and prepare the Multi-Crop Disease Dataset (YOLO format) for training.

Step 1:  python preprocessing/prepare_data.py inspect --src /path/to/extracted/dataset
Step 2:  python preprocessing/prepare_data.py build   --src /path/to/extracted/dataset --out /kaggle/working/data
Always run `inspect` first: the exact folder layout of the download was not verified.
"""
import argparse
import csv
import os
import random
import shutil
from collections import Counter
from pathlib import Path

import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
CROPS = ["banana", "chilli", "radish", "groundnut", "cauliflower"]
SKIP_TXT = {"classes.txt", "readme.txt", "readme.dataset.txt", "readme.roboflow.txt"}


def guess_crop(path: Path) -> str:
    for part in (p.lower() for p in path.parts):
        for c in CROPS:
            if c in part:
                return c
    return "unknown"


def find_names(src: Path):
    for y in src.rglob("*.yaml"):
        try:
            d = yaml.safe_load(y.read_text())
        except Exception:
            continue
        if isinstance(d, dict) and "names" in d:
            n = d["names"]
            if isinstance(n, dict):
                n = [n[k] for k in sorted(n)]
            return list(n), y
    for c in src.rglob("classes.txt"):
        return [l.strip() for l in c.read_text().splitlines() if l.strip()], c
    return None, None


def index_files(src: Path):
    images = [p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT]
    labels = [p for p in src.rglob("*.txt") if p.name.lower() not in SKIP_TXT]
    by_stem = {}
    for l in labels:
        by_stem.setdefault(l.stem, []).append(l)
    return images, labels, by_stem


def find_label(img: Path, by_stem):
    same = img.with_suffix(".txt")
    if same.exists():
        return same
    parts = list(img.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            alt = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
            if alt.exists():
                return alt
    c = by_stem.get(img.stem, [])
    return c[0] if len(c) == 1 else None


def inspect(src: Path):
    images, labels, by_stem = index_files(src)
    names, where = find_names(src)
    print(f"Images found : {len(images)}")
    print(f"Label files  : {len(labels)}")
    print(f"Class names  : {len(names) if names else 'NOT FOUND'}  (from {where})")
    if names:
        for i, n in enumerate(names):
            print(f"   {i:>2}  {n}")
    print("\nTop-level structure:")
    for p in sorted(src.iterdir())[:30]:
        print("  ", p.name + ("/" if p.is_dir() else ""))
    ids, bad, unlabeled, per_crop = Counter(), 0, 0, Counter()
    for img in images:
        per_crop[guess_crop(img)] += 1
        lab = find_label(img, by_stem)
        if lab is None:
            unlabeled += 1
            continue
        for line in lab.read_text().splitlines():
            f = line.split()
            if not f:
                continue
            if len(f) != 5:
                bad += 1
                continue
            ids[int(float(f[0]))] += 1
    print(f"\nImages without a matching label file: {unlabeled}")
    print(f"Label lines that are not 5 fields (polygons/bad): {bad}")
    print(f"Images per guessed crop (from folder names; real crop comes from class names): {dict(per_crop)}")
    sp = Counter(existing_split(i, src) or "none" for i in images)
    print(f"Images per existing split folder: {dict(sp)}")
    print(f"Class ids used in labels (id: boxes): {dict(sorted(ids.items()))}")
    if names and ids and max(ids) >= len(names):
        print("WARNING: label ids exceed the number of class names - check class mapping!")
    print("\nIf class ids look inconsistent between crop folders (e.g. each crop restarts at 0),"
          " the build step must remap them per folder.")


def crop_from_labels(lab: Path, names, fallback: str):
    """Crop = most common crop keyword among the class names used in this label file."""
    cnt = Counter()
    for line in lab.read_text().splitlines():
        f = line.split()
        if len(f) == 5:
            i = int(float(f[0]))
            if 0 <= i < len(names):
                low = str(names[i]).lower()
                for c in CROPS:
                    if c in low:
                        cnt[c] += 1
    return cnt.most_common(1)[0][0] if cnt else fallback


def existing_split(img: Path, src: Path):
    """Roboflow exports put images under train/ valid/ test/. Return that split or None."""
    rel = img.relative_to(src).parts
    mapping = {"train": "train", "valid": "val", "val": "val", "test": "test"}
    return mapping.get(rel[0].lower()) if len(rel) > 1 else None


def build(src: Path, out: Path, seed: int, copy: bool, resplit: bool, ratios=(0.8, 0.1, 0.1)):
    images, _, by_stem = index_files(src)
    names, _ = find_names(src)
    if names is None:
        raise SystemExit("No class names found (data.yaml / classes.txt). Run `inspect` and add names manually.")
    pairs = []
    for img in images:
        lab = find_label(img, by_stem)
        if lab is not None:
            pairs.append((img, lab))
    print(f"{len(pairs)} image/label pairs ({len(images) - len(pairs)} images skipped: no label file)")

    use_existing = (not resplit) and all(existing_split(i, src) for i, _ in pairs) and len(pairs) > 0
    print("Using the dataset's own train/valid/test split" if use_existing else "Creating a new random split")

    if out.exists():
        shutil.rmtree(out)
    for s_ in ("train", "val", "test"):
        (out / "images" / s_).mkdir(parents=True)
        (out / "labels" / s_).mkdir(parents=True)

    assign = {}
    if use_existing:
        for img, lab in pairs:
            assign[img] = existing_split(img, src)
    else:
        rng = random.Random(seed)
        groups = {}
        for img, lab in pairs:
            groups.setdefault(img.parent, []).append((img, lab))
        for _, items in sorted(groups.items(), key=lambda kv: str(kv[0])):
            rng.shuffle(items)
            n = len(items)
            n_tr, n_va = int(n * ratios[0]), int(n * ratios[1])
            for k, (img, _) in enumerate(items):
                assign[img] = "train" if k < n_tr else "val" if k < n_tr + n_va else "test"

    rows, idx = [], 0
    for img, lab in sorted(pairs, key=lambda t: str(t[0])):
        split = assign[img]
        name = f"{idx:06d}_{img.stem}"
        idx += 1
        dst = out / "images" / split / (name + img.suffix.lower())
        if copy:
            shutil.copy2(img, dst)
        else:
            os.symlink(img.resolve(), dst)
        shutil.copy2(lab, out / "labels" / split / (name + ".txt"))
        rows.append([name + img.suffix.lower(), split, crop_from_labels(lab, names, guess_crop(img))])

    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "split", "crop"])
        w.writerows(rows)

    data = {"path": str(out.resolve()), "train": "images/train", "val": "images/val",
            "test": "images/test", "names": {i: n for i, n in enumerate(names)}}
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    print("Split sizes:", dict(Counter(r[1] for r in rows)))
    print("Images per crop:", dict(Counter(r[2] for r in rows)))
    if any(r[2] == "unknown" for r in rows):
        print("WARNING: some images have crop 'unknown' - class names may not contain the crop name.")
    print("Wrote", out / "data.yaml")
    print("NOTE: Roboflow exports may contain augmented copies, and images of the same leaf can be "
          "near-duplicates. Check README.roboflow.txt and mention leakage risk in your report.")


def resolve_src(src: Path) -> Path:
    """If the zip was nested (folder inside folder), move to the folder that holds data.yaml."""
    ys = sorted(src.rglob("data.yaml"), key=lambda p: len(p.parts))
    if ys and ys[0].parent != src:
        print(f"Using dataset root: {ys[0].parent}")
        return ys[0].parent
    return src


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["inspect", "build"])
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--copy", action="store_true", help="copy images instead of symlinking")
    ap.add_argument("--resplit", action="store_true", help="ignore the dataset's own split and re-split randomly")
    a = ap.parse_args()
    a.src = resolve_src(a.src)
    inspect(a.src) if a.mode == "inspect" else build(a.src, a.out, a.seed, a.copy, a.resplit)
