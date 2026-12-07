# Multi-Crop Plant Disease Detection with Attention-Enhanced YOLOv8

Detects and localizes disease regions in plant photos (banana, chilli, radish, groundnut, cauliflower), compares baseline YOLOv8n vs YOLOv8n + CBAM, runs a leave-one-crop-out generalization study, and serves results through a Streamlit app.

## 1. Dataset to download

**Multi-Crop Disease Dataset** (Mendeley Data, free, CC BY 4.0 per its listing)

- Page: https://data.mendeley.com/datasets/6243z8r6t6/1
- DOI: 10.17632/6243z8r6t6.1
- Click Download and unzip the dataset.
- Do NOT use the "ARTEN-Enhanced" dataset (s2sxywhtx5).
- Upload the unzipped folder to Kaggle as `multi-crop-disease-dataset`.

Optional later: PlantDoc, PlantVillage, Plant Pathology 2021.

## 2. Train on Kaggle

1. Zip this project folder and upload it as a second Kaggle Dataset (`plant-disease-code`).
2. New Notebook → File → Import → `notebooks/kaggle_train.ipynb`.
3. Add both datasets as inputs. Settings: GPU on, Internet on.
4. Edit the two path cells (`SRC` and the `cp` line) to match your dataset names.
5. Run `inspect` first and read it. Do a 3-epoch smoke test before the full 50.
6. Download `results.zip` from the Output panel.

## 3. Run the app locally (VS Code)

```bash
pip install -r requirements.txt
# Put the best.pt you want to use into weights/best.pt
streamlit run app/app.py
```

Before you have trained weights, you can still check that the app starts.

## 4. Files

- `preprocessing/prepare_data.py` — inspect + build, data.yaml and manifest.
- `models/cbam.py` — attention module.
- `models/yolov8n_cbam.yaml` — model definition.
- `training/train.py` — baseline or CBAM training.
- `training/evaluate.py` — metrics (P, R, F1, mAP50, mAP50-95, per class/crop).
- `experiments/cross_crop.py` — leave-one-crop-out experiment.
- `app/app.py` — Streamlit demo.

## 5. Known limitations

- Random split may leak near-duplicate images between train and test, inflating scores.
- Boxes on one image show multiple infected regions, not proven co-infection on one leaf.
- The model only knows the five crops.
- The cross-crop test uses a merged "disease" class because disease labels are crop-specific.
- CBAM is placed once (after SPPF). Its channel number in the YAML must be changed if you switch to YOLOv8s (512).
- Single-seed results: differences of ~1 mAP point between baseline and CBAM may be noise. Repeat with 2–3 seeds if possible.