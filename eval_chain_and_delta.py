"""
Experiment #3: Dual-Stage Perception Chain & Coverage Ratio (delta) Evaluation
=============================================================================
Evaluates the two-stage YOLO pipeline (Phase 1 parts_model.pt -> Phase 2 best.pt)
and deterministic Agent A (api/agents/classifier.py) on the Humans in the Loop
dataset (or any dataset with both 21-part masks and damage masks in COCO or
YOLO-seg format). Runs locally or on Google Colab without modifying api/ or ui/.

Metrics computed:
  1. Domain Shift (Full Image vs. Cropped Part Image vs. Oracle GT Crop):
     Precision, Recall, F1, Mean Mask IoU, Mask mAP@50, Mask mAP@50-95.
  2. Coverage Ratio (delta = |M_dmg ∩ M_part| / |M_part| * 100):
     MAE, RMSE, Median Absolute Error, Pearson r, Spearman rho (delta_pred vs delta_gt).
  3. Downstream Agent A (REPAIR / REPLACE) Agreement:
     Accuracy, F1 (Replace & Macro), Cohen's kappa, confusion matrix.
  4. Threshold Sensitivity Analysis (30%, 40%, 50%):
     Agreement stability across thresholds + count of parts switching REPAIR <-> REPLACE.

Usage (local or Colab):
  python revision_eval/eval_chain_and_delta.py \
      --dataset-dir /path/to/hitl_dataset \
      --parts-model parts_model.pt \
      --damage-model best.pt
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy import stats

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REVISION_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import api.agents.classifier as classifier  # noqa: E402


# 21 canonical part classes from api/config/parts_registry.json
CANONICAL_PARTS = set(classifier.PARTS_REGISTRY.keys())

# 6 canonical damage classes from api/vision/yolo_pipeline.py
CANONICAL_DAMAGES = {"dent", "scratch", "crack", "shatter", "broken_lamp", "flat_tire"}

# Normalization aliases for COCO/YOLO class names
PART_ALIASES = {
    "front_bumper": "front-bumper",
    "rear_bumper": "back-bumper",
    "rear-bumper": "back-bumper",
    "back_bumper": "back-bumper",
    "front_door": "front-door",
    "back_door": "back-door",
    "rear_door": "back-door",
    "rear-door": "back-door",
    "bonnet": "hood",
    "trunk_lid": "trunk",
    "boot": "trunk",
    "front_fender": "fender",
    "quarter_panel": "quarter-panel",
    "rear_fender": "quarter-panel",
    "rocker_panel": "rocker-panel",
    "front_windshield": "windshield",
    "windscreen": "windshield",
    "back_windshield": "back-windshield",
    "rear_windshield": "back-windshield",
    "rear-windshield": "back-windshield",
    "front_window": "front-window",
    "back_window": "back-window",
    "rear_window": "back-window",
    "rear-window": "back-window",
    "headlamp": "headlight",
    "front_light": "headlight",
    "tail_light": "tail-light",
    "taillight": "tail-light",
    "rear_light": "tail-light",
    "side_mirror": "mirror",
    "wing_mirror": "mirror",
    "front_grille": "grille",
    "license_plate": "license-plate",
    "number_plate": "license-plate",
    "front_wheel": "front-wheel",
    "back_wheel": "back-wheel",
    "rear_wheel": "back-wheel",
    "rear-wheel": "back-wheel",
}

DAMAGE_ALIASES = {
    "dent": "dent",
    "scratch": "scratch",
    "crack": "crack",
    "shatter": "shatter",
    "glass_shatter": "shatter",
    "glass shatter": "shatter",
    "shattered_glass": "shatter",
    "broken_glass": "shatter",
    "broken_lamp": "broken_lamp",
    "broken lamp": "broken_lamp",
    "lamp_broken": "broken_lamp",
    "lamp broken": "broken_lamp",
    "broken_light": "broken_lamp",
    "flat_tire": "flat_tire",
    "flat tire": "flat_tire",
    "tire_flat": "flat_tire",
    "tire flat": "flat_tire",
}


def normalize_part_name(raw: str) -> str | None:
    s = raw.strip().lower().replace(" ", "_")
    if s in PART_ALIASES:
        return PART_ALIASES[s]
    s_hyphen = s.replace("_", "-")
    if s_hyphen in CANONICAL_PARTS:
        return s_hyphen
    if s in CANONICAL_PARTS:
        return s
    return None


def normalize_damage_name(raw: str) -> str | None:
    s = raw.strip().lower()
    if s in DAMAGE_ALIASES:
        return DAMAGE_ALIASES[s]
    s_under = s.replace("-", "_").replace(" ", "_")
    if s_under in DAMAGE_ALIASES:
        return DAMAGE_ALIASES[s_under]
    if s_under in CANONICAL_DAMAGES:
        return s_under
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Annotation Loaders (COCO JSON & YOLO-seg)
# ─────────────────────────────────────────────────────────────────────────────
def polygon_to_mask(polygons: list[list[float]], h: int, w: int) -> np.ndarray:
    """Rasterize COCO polygon list [[x1, y1, ...], ...] into uint8 binary mask (0/1)."""
    mask = np.zeros((h, w), dtype=np.uint8)
    for poly in polygons:
        if len(poly) < 6:
            continue
        pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
        pts_int = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mask, [pts_int], 1)
    return mask


def coco_seg_to_mask(seg: Any, h: int, w: int) -> np.ndarray:
    """Decode COCO polygon or RLE segmentation into binary mask (0/1)."""
    if isinstance(seg, list):
        return polygon_to_mask(seg, h, w)
    if isinstance(seg, dict) and "counts" in seg:
        try:
            from pycocotools import mask as mask_utils

            rle = seg
            if isinstance(rle["counts"], list):
                rle = mask_utils.frPyObjects(rle, h, w)
            m = mask_utils.decode(rle)
            return (m > 0).astype(np.uint8)
        except ImportError:
            # Pure-Python uncompressed RLE fallback
            counts = seg["counts"]
            if isinstance(counts, list):
                flat = np.zeros(h * w, dtype=np.uint8)
                pos = 0
                val = 0
                for c in counts:
                    if val == 1:
                        flat[pos : pos + c] = 1
                    pos += c
                    val ^= 1
                return flat.reshape((w, h)).T
    return np.zeros((h, w), dtype=np.uint8)


def find_image_file(base_dir: Path, file_name: str, dataset_dir: Path) -> Path | None:
    candidates = [
        base_dir / file_name,
        base_dir / "images" / file_name,
        base_dir / Path(file_name).name,
        base_dir / "images" / Path(file_name).name,
        dataset_dir / file_name,
        dataset_dir / "images" / Path(file_name).name,
    ]
    for c in candidates:
        if c.is_file():
            return c
    # Last resort: rglob by filename
    target = Path(file_name).name
    for p in dataset_dir.rglob(target):
        if p.is_file():
            return p
    return None


def parse_coco_annotations(
    json_paths: list[Path],
    dataset_dir: Path,
    role_filter: str | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Parse one or more COCO JSONs.
    Returns dict keyed by resolved image path string:
      { "image_path": Path, "width": int, "height": int, "parts": [...], "damages": [...] }
    """
    records: dict[str, dict[str, Any]] = {}

    for jp in json_paths:
        with open(jp, "r", encoding="utf-8") as f:
            coco = json.load(f)

        cat_map = {c["id"]: c["name"] for c in coco.get("categories", [])}
        img_map = {im["id"]: im for im in coco.get("images", [])}

        # Pre-resolve image paths
        img_id_to_key: dict[int, str] = {}
        for im_id, im in img_map.items():
            img_path = find_image_file(jp.parent, im["file_name"], dataset_dir)
            if img_path is None:
                continue
            key = str(img_path.resolve())
            img_id_to_key[im_id] = key
            if key not in records:
                w = int(im.get("width") or 0)
                h = int(im.get("height") or 0)
                if w == 0 or h == 0:
                    with Image.open(img_path) as pil_im:
                        w, h = pil_im.size
                records[key] = {
                    "image_path": img_path,
                    "width": w,
                    "height": h,
                    "parts": [],
                    "damages": [],
                }

        for ann in coco.get("annotations", []):
            im_id = ann.get("image_id")
            if im_id not in img_id_to_key:
                continue
            rec = records[img_id_to_key[im_id]]
            raw_cat = cat_map.get(ann.get("category_id"), "")
            seg = ann.get("segmentation")
            if not seg:
                continue
            mask = coco_seg_to_mask(seg, rec["height"], rec["width"])
            if int(mask.sum()) == 0:
                continue

            if role_filter != "damages":
                p_name = normalize_part_name(raw_cat)
                if p_name is not None:
                    rec["parts"].append({"class_name": p_name, "mask": mask})
                    continue

            if role_filter != "parts":
                d_name = normalize_damage_name(raw_cat)
                if d_name is not None:
                    rec["damages"].append({"class_name": d_name, "mask": mask})

    return records


def load_yolo_seg_names(yaml_or_dir: Path) -> dict[int, str]:
    """Try reading class names from data.yaml or classes.txt."""
    for cand in [yaml_or_dir / "data.yaml", yaml_or_dir.parent / "data.yaml"]:
        if cand.is_file():
            text = cand.read_text(encoding="utf-8")
            names: dict[int, str] = {}
            in_names = False
            for line in text.splitlines():
                s = line.strip()
                if s.startswith("names:"):
                    in_names = True
                    if "[" in s and "]" in s:
                        inside = s[s.index("[") + 1 : s.index("]")]
                        for idx, item in enumerate(inside.split(",")):
                            names[idx] = item.strip().strip("'\"")
                        return names
                    continue
                if in_names:
                    if ":" in s and not s.startswith("#"):
                        k, v = s.split(":", 1)
                        if k.strip().isdigit():
                            names[int(k.strip())] = v.strip().strip("'\"")
                    elif s.startswith("- "):
                        names[len(names)] = s[2:].strip().strip("'\"")
                    elif s and not s.startswith("#"):
                        break
            if names:
                return names
    return {}


def parse_yolo_seg_dataset(
    dataset_dir: Path,
    parts_names: dict[int, str],
    damage_names: dict[int, str],
    split: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Fallback loader for YOLO-seg directory structure (parts/ + damages/ or unified labels/)."""
    records: dict[str, dict[str, Any]] = {}
    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def _scan_branch(branch_dir: Path, idx_to_name: dict[int, str], kind: str) -> None:
        search_root = branch_dir / split if (split and (branch_dir / split).exists()) else branch_dir
        for img_path in search_root.rglob("*"):
            if img_path.suffix.lower() not in img_exts:
                continue
            # Corresponding .txt label
            lbl_candidates = [
                Path(str(img_path).replace(f"{img_path.parent.name}", "labels")).with_suffix(".txt"),
                img_path.parent.parent / "labels" / f"{img_path.stem}.txt",
                img_path.with_suffix(".txt"),
            ]
            lbl_path = next((p for p in lbl_candidates if p.is_file()), None)
            if lbl_path is None:
                continue

            with Image.open(img_path) as pil_im:
                w, h = pil_im.size
            key = img_path.stem  # match across parts/ and damages/ by stem
            if key not in records:
                records[key] = {"image_path": img_path, "width": w, "height": h, "parts": [], "damages": []}

            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                vals = line.strip().split()
                if len(vals) < 7:
                    continue
                cls_id = int(float(vals[0]))
                raw_name = idx_to_name.get(cls_id, "")
                coords = np.array([float(x) for x in vals[1:]], dtype=np.float32).reshape(-1, 2)
                coords[:, 0] *= w
                coords[:, 1] *= h
                pts = np.round(coords).astype(np.int32).reshape(-1, 1, 2)
                mask = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(mask, [pts], 1)
                if int(mask.sum()) == 0:
                    continue

                if kind in ("parts", "both"):
                    pn = normalize_part_name(raw_name)
                    if pn:
                        records[key]["parts"].append({"class_name": pn, "mask": mask})
                        continue
                if kind in ("damages", "both"):
                    dn = normalize_damage_name(raw_name)
                    if dn:
                        records[key]["damages"].append({"class_name": dn, "mask": mask})

    parts_sub = dataset_dir / "parts"
    dmgs_sub = dataset_dir / "damages"
    if parts_sub.exists() and dmgs_sub.exists():
        p_map = load_yolo_seg_names(parts_sub) or parts_names
        d_map = load_yolo_seg_names(dmgs_sub) or damage_names
        _scan_branch(parts_sub, p_map, "parts")
        _scan_branch(dmgs_sub, d_map, "damages")
    else:
        combined_map = load_yolo_seg_names(dataset_dir)
        _scan_branch(dataset_dir, combined_map, "both")

    return records


def load_dataset(
    dataset_dir: Path,
    parts_coco: Path | None,
    damages_coco: Path | None,
    parts_model_names: dict[int, str],
    damage_model_names: dict[int, str],
    split: str | None,
) -> list[dict[str, Any]]:
    if parts_coco or damages_coco:
        merged: dict[str, dict[str, Any]] = {}
        if parts_coco:
            merged = parse_coco_annotations([parts_coco], dataset_dir, role_filter="parts")
        if damages_coco:
            d_recs = parse_coco_annotations([damages_coco], dataset_dir, role_filter="damages")
            for k, v in d_recs.items():
                if k in merged:
                    merged[k]["damages"].extend(v["damages"])
                else:
                    merged[k] = v
        dataset = list(merged.values())
    else:
        coco_jsons = sorted(dataset_dir.rglob("*.json"))
        if split:
            split_jsons = [j for j in coco_jsons if split.lower() in str(j).lower()]
            if split_jsons:
                coco_jsons = split_jsons
        if coco_jsons:
            merged = parse_coco_annotations(coco_jsons, dataset_dir)
            dataset = list(merged.values())
        else:
            yolo_recs = parse_yolo_seg_dataset(dataset_dir, parts_model_names, damage_model_names, split)
            dataset = list(yolo_recs.values())

    # Keep images that have at least one GT part or damage annotation
    return [r for r in dataset if r["parts"] or r["damages"]]


# ─────────────────────────────────────────────────────────────────────────────
# Mask Geometry & Detection Metrics
# ─────────────────────────────────────────────────────────────────────────────
def mask_iou(m1: np.ndarray, m2: np.ndarray) -> float:
    inter = int(np.logical_and(m1, m2).sum())
    if inter == 0:
        return 0.0
    union = int(np.logical_or(m1, m2).sum())
    return inter / union if union > 0 else 0.0


def extract_yolo_predictions(
    yolo_result: Any,
    h: int,
    w: int,
    normalizer_fn: Any,
) -> list[dict[str, Any]]:
    """Extract normalized (class_name, conf, full-res uint8 binary mask) predictions."""
    preds: list[dict[str, Any]] = []
    if yolo_result.boxes is None or len(yolo_result.boxes) == 0:
        return preds
    has_masks = yolo_result.masks is not None
    names = yolo_result.names

    for i, box in enumerate(yolo_result.boxes):
        cls_id = int(box.cls[0].item())
        cls_name = normalizer_fn(str(names[cls_id]))
        if cls_name is None:
            continue
        conf = float(box.conf[0].item())
        mask = np.zeros((h, w), dtype=np.uint8)
        if has_masks and len(yolo_result.masks.xy) > i and len(yolo_result.masks.xy[i]) >= 3:
            pts = np.array(yolo_result.masks.xy[i], dtype=np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(mask, [pts], 1)
        else:
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            mask[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = 1

        if int(mask.sum()) > 0:
            preds.append({"class_name": cls_name, "conf": conf, "mask": mask})
    return preds


def make_masked_part_crop(orig_bgr: np.ndarray, part_mask: np.ndarray, pad: int = 10) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """
    Reproduce api/vision/yolo_pipeline.py lines 107-116:
    Mask out background, pad bounding box by 10 px, return RGB PIL crop + (tx1, ty1, tx2, ty2).
    """
    h, w = orig_bgr.shape[:2]
    ys, xs = np.where(part_mask > 0)
    ty1 = max(0, int(ys.min()) - pad)
    ty2 = min(h, int(ys.max()) + 1 + pad)
    tx1 = max(0, int(xs.min()) - pad)
    tx2 = min(w, int(xs.max()) + 1 + pad)

    masked_bgr = np.zeros_like(orig_bgr)
    masked_bgr[part_mask > 0] = orig_bgr[part_mask > 0]
    crop_bgr = masked_bgr[ty1:ty2, tx1:tx2]
    crop_pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
    return crop_pil, (tx1, ty1, tx2, ty2)


def compute_ap_from_pr(tp: np.ndarray, fp: np.ndarray, n_gt: int) -> float:
    if n_gt == 0:
        return float("nan")
    if len(tp) == 0:
        return 0.0
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    rec = tp_cum / n_gt
    prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    # All-point interpolation (COCO / Ultralytics style)
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mprec = np.concatenate(([1.0], prec, [0.0]))
    for i in range(len(mprec) - 2, -1, -1):
        mprec[i] = max(mprec[i], mprec[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mprec[idx + 1]))


def evaluate_damage_detection(
    gt_per_image: list[list[dict[str, Any]]],
    pred_per_image: list[list[dict[str, Any]]],
    iou_match: float = 0.50,
) -> dict[str, Any]:
    """Compute Precision, Recall, F1, Mean TP Mask IoU, Mask mAP@50, and Mask mAP@50-95."""
    iou_thresholds = [round(0.50 + 0.05 * k, 2) for k in range(10)]
    classes = sorted(CANONICAL_DAMAGES)

    per_class: dict[str, Any] = {}
    total_tp = 0
    total_fp = 0
    total_fn = 0
    all_tp_ious: list[float] = []

    for cls in classes:
        cls_gt_count = sum(sum(1 for g in imgs if g["class_name"] == cls) for imgs in gt_per_image)
        # Collect all predictions of this class across dataset with image index
        cls_preds = []
        for img_idx, preds in enumerate(pred_per_image):
            for p in preds:
                if p["class_name"] == cls:
                    cls_preds.append((p["conf"], img_idx, p["mask"]))
        cls_preds.sort(key=lambda x: x[0], reverse=True)

        # Evaluate at each IoU threshold for mAP@50-95
        aps_by_thr: dict[float, float] = {}
        tp_50 = 0
        fp_50 = 0
        cls_ious_50: list[float] = []

        for thr in iou_thresholds:
            matched_gt = [set() for _ in gt_per_image]
            tp_arr = np.zeros(len(cls_preds), dtype=np.float64)
            fp_arr = np.zeros(len(cls_preds), dtype=np.float64)

            for p_idx, (_conf, img_idx, p_mask) in enumerate(cls_preds):
                gt_candidates = [
                    (g_idx, g["mask"])
                    for g_idx, g in enumerate(gt_per_image[img_idx])
                    if g["class_name"] == cls
                ]
                best_iou = 0.0
                best_g_idx = -1
                for g_idx, g_mask in gt_candidates:
                    if g_idx in matched_gt[img_idx]:
                        continue
                    iou_val = mask_iou(p_mask, g_mask)
                    if iou_val > best_iou:
                        best_iou = iou_val
                        best_g_idx = g_idx

                if best_iou >= thr and best_g_idx >= 0:
                    matched_gt[img_idx].add(best_g_idx)
                    tp_arr[p_idx] = 1.0
                    if thr == 0.50:
                        cls_ious_50.append(best_iou)
                else:
                    fp_arr[p_idx] = 1.0

            aps_by_thr[thr] = compute_ap_from_pr(tp_arr, fp_arr, cls_gt_count)
            if thr == iou_match:
                tp_50 = int(tp_arr.sum())
                fp_50 = int(fp_arr.sum())

        fn_50 = cls_gt_count - tp_50
        prec = tp_50 / (tp_50 + fp_50) if (tp_50 + fp_50) > 0 else 0.0
        rec = tp_50 / cls_gt_count if cls_gt_count > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        valid_aps = [v for v in aps_by_thr.values() if not math.isnan(v)]
        ap50 = aps_by_thr.get(0.50, float("nan"))
        ap50_95 = float(np.mean(valid_aps)) if valid_aps else float("nan")

        total_tp += tp_50
        total_fp += fp_50
        total_fn += fn_50
        all_tp_ious.extend(cls_ious_50)

        per_class[cls] = {
            "gt_count": cls_gt_count,
            "pred_count": len(cls_preds),
            "tp": tp_50,
            "fp": fp_50,
            "fn": fn_50,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "mean_tp_iou": round(float(np.mean(cls_ious_50)), 4) if cls_ious_50 else None,
            "ap50": round(ap50, 4) if not math.isnan(ap50) else None,
            "ap50_95": round(ap50_95, 4) if not math.isnan(ap50_95) else None,
        }

    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0
    ap50_vals = [v["ap50"] for v in per_class.values() if v["ap50"] is not None]
    ap50_95_vals = [v["ap50_95"] for v in per_class.values() if v["ap50_95"] is not None]

    return {
        "micro_precision": round(micro_p, 4),
        "micro_recall": round(micro_r, 4),
        "micro_f1": round(micro_f1, 4),
        "mean_tp_mask_iou": round(float(np.mean(all_tp_ious)), 4) if all_tp_ious else None,
        "map50": round(float(np.mean(ap50_vals)), 4) if ap50_vals else None,
        "map50_95": round(float(np.mean(ap50_95_vals)), 4) if ap50_95_vals else None,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "per_class": per_class,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Agent A Classification Metrics & Threshold Sensitivity
# ─────────────────────────────────────────────────────────────────────────────
def run_agent_a_at_threshold(part: str, dmg_type: str, delta: float, threshold: float) -> str:
    orig_thr = classifier.REPLACE_COVERAGE_THRESHOLD
    try:
        classifier.REPLACE_COVERAGE_THRESHOLD = threshold
        res = classifier.classify_part(part, dmg_type, delta)
        return str(res["action"])
    finally:
        classifier.REPLACE_COVERAGE_THRESHOLD = orig_thr


def compute_binary_agreement(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    """Compute Accuracy, F1 (REPLACE positive & Macro), and Cohen's kappa for REPAIR vs REPLACE."""
    pairs = [(t, p) for t, p in zip(y_true, y_pred) if t in ("REPAIR", "REPLACE") and p in ("REPAIR", "REPLACE")]
    n = len(pairs)
    if n == 0:
        return {"n": 0, "accuracy": None, "f1_replace": None, "macro_f1": None, "cohens_kappa": None}

    tp = sum(1 for t, p in pairs if t == "REPLACE" and p == "REPLACE")
    tn = sum(1 for t, p in pairs if t == "REPAIR" and p == "REPAIR")
    fp = sum(1 for t, p in pairs if t == "REPAIR" and p == "REPLACE")
    fn = sum(1 for t, p in pairs if t == "REPLACE" and p == "REPAIR")

    acc = (tp + tn) / n
    prec_rep = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec_rep = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_rep = (2 * prec_rep * rec_rep / (prec_rep + rec_rep)) if (prec_rep + rec_rep) > 0 else 0.0

    prec_rpr = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    rec_rpr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1_rpr = (2 * prec_rpr * rec_rpr / (prec_rpr + rec_rpr)) if (prec_rpr + rec_rpr) > 0 else 0.0
    macro_f1 = (f1_rep + f1_rpr) / 2.0

    # Cohen's kappa
    p_yes_gt = (tp + fn) / n
    p_yes_pr = (tp + fp) / n
    p_no_gt = (tn + fp) / n
    p_no_pr = (tn + fn) / n
    p_e = p_yes_gt * p_yes_pr + p_no_gt * p_no_pr
    kappa = (acc - p_e) / (1.0 - p_e) if (1.0 - p_e) > 1e-12 else 1.0

    return {
        "n": n,
        "accuracy": round(acc, 4),
        "f1_replace": round(f1_rep, 4),
        "macro_f1": round(macro_f1, 4),
        "cohens_kappa": round(kappa, 4),
        "confusion_matrix": {
            "gt_REPLACE_pred_REPLACE": tp,
            "gt_REPAIR_pred_REPAIR": tn,
            "gt_REPAIR_pred_REPLACE": fp,
            "gt_REPLACE_pred_REPAIR": fn,
        },
    }


def compute_delta_stats(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    if not pairs:
        return {"n": 0}
    gt = np.array([p["delta_gt"] for p in pairs], dtype=float)
    pr = np.array([p["delta_pred"] for p in pairs], dtype=float)
    err = pr - gt
    abs_err = np.abs(err)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    med_ae = float(np.median(abs_err))

    pearson_r, pearson_p = (float("nan"), float("nan"))
    spearman_r, spearman_p = (float("nan"), float("nan"))
    if len(pairs) >= 3 and np.std(gt) > 0 and np.std(pr) > 0:
        r_res = stats.pearsonr(gt, pr)
        s_res = stats.spearmanr(gt, pr)
        pearson_r, pearson_p = float(r_res.statistic), float(r_res.pvalue)
        spearman_r, spearman_p = float(s_res.statistic), float(s_res.pvalue)

    return {
        "n": len(pairs),
        "mean_delta_gt": round(float(np.mean(gt)), 2),
        "mean_delta_pred": round(float(np.mean(pr)), 2),
        "mae_pp": round(mae, 2),
        "rmse_pp": round(rmse, 2),
        "median_ae_pp": round(med_ae, 2),
        "pearson_r": round(pearson_r, 4) if not math.isnan(pearson_r) else None,
        "pearson_p": round(pearson_p, 6) if not math.isnan(pearson_p) else None,
        "spearman_rho": round(spearman_r, 4) if not math.isnan(spearman_r) else None,
        "spearman_p": round(spearman_p, 6) if not math.isnan(spearman_p) else None,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Core Evaluation Runner
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_dataset(
    records: list[dict[str, Any]],
    parts_model: Any,
    damage_model: Any,
    conf_parts: float,
    conf_dmg: float,
    iou_match: float,
) -> dict[str, Any]:
    gt_dmgs_all: list[list[dict[str, Any]]] = []
    full_preds_all: list[list[dict[str, Any]]] = []
    crop_preds_all: list[list[dict[str, Any]]] = []
    oracle_crop_preds_all: list[list[dict[str, Any]]] = []

    matched_pairs_both_detected: list[dict[str, Any]] = []
    matched_pairs_incl_misses: list[dict[str, Any]] = []

    for idx, rec in enumerate(records, 1):
        img_path = rec["image_path"]
        h, w = rec["height"], rec["width"]
        orig_bgr = cv2.imread(str(img_path))
        if orig_bgr is None:
            continue
        if orig_bgr.shape[0] != h or orig_bgr.shape[1] != w:
            h, w = orig_bgr.shape[:2]

        gt_parts = rec["parts"]
        gt_damages = rec["damages"]
        gt_dmgs_all.append(gt_damages)

        # ── 1A. Phase 2 best.pt directly on FULL image ──
        res_full = damage_model(str(img_path), conf=conf_dmg, verbose=False)[0]
        full_preds = extract_yolo_predictions(res_full, h, w, normalize_damage_name)
        full_preds_all.append(full_preds)

        # ── 1B. Phase 1 parts_model.pt -> Phase 2 best.pt on PREDICTED part crops ──
        res_parts = parts_model(str(img_path), conf=conf_parts, verbose=False)[0]
        pred_parts = extract_yolo_predictions(res_parts, h, w, normalize_part_name)

        crop_preds_img: list[dict[str, Any]] = []
        pred_part_dmg_masks: list[dict[str, np.ndarray]] = []

        for pp in pred_parts:
            crop_pil, (tx1, ty1, tx2, ty2) = make_masked_part_crop(orig_bgr, pp["mask"], pad=10)
            ch, cw = ty2 - ty1, tx2 - tx1
            if ch <= 2 or cw <= 2:
                continue
            res_crop = damage_model(crop_pil, conf=conf_dmg, verbose=False)[0]
            local_dmgs = extract_yolo_predictions(res_crop, ch, cw, normalize_damage_name)

            by_type: dict[str, np.ndarray] = {}
            for ld in local_dmgs:
                full_mask = np.zeros((h, w), dtype=np.uint8)
                full_mask[ty1:ty2, tx1:tx2] = ld["mask"]
                # Intersect with predicted part mask to strictly measure damage on part
                full_mask_on_part = np.logical_and(full_mask > 0, pp["mask"] > 0).astype(np.uint8)
                if int(full_mask_on_part.sum()) == 0:
                    full_mask_on_part = full_mask
                crop_preds_img.append({
                    "class_name": ld["class_name"],
                    "conf": ld["conf"],
                    "mask": full_mask_on_part,
                })
                if ld["class_name"] not in by_type:
                    by_type[ld["class_name"]] = np.zeros((h, w), dtype=np.uint8)
                by_type[ld["class_name"]] = np.maximum(by_type[ld["class_name"]], full_mask_on_part)

            pred_part_dmg_masks.append(by_type)

        crop_preds_all.append(crop_preds_img)

        # ── 1C. Oracle GT-part crops (separates Phase 2 domain shift from Phase 1 errors) ──
        oracle_preds_img: list[dict[str, Any]] = []
        for gp in gt_parts:
            crop_pil, (tx1, ty1, tx2, ty2) = make_masked_part_crop(orig_bgr, gp["mask"], pad=10)
            ch, cw = ty2 - ty1, tx2 - tx1
            if ch <= 2 or cw <= 2:
                continue
            res_oc = damage_model(crop_pil, conf=conf_dmg, verbose=False)[0]
            local_dmgs = extract_yolo_predictions(res_oc, ch, cw, normalize_damage_name)
            for ld in local_dmgs:
                full_mask = np.zeros((h, w), dtype=np.uint8)
                full_mask[ty1:ty2, tx1:tx2] = ld["mask"]
                oracle_preds_img.append({
                    "class_name": ld["class_name"],
                    "conf": ld["conf"],
                    "mask": np.logical_and(full_mask > 0, gp["mask"] > 0).astype(np.uint8),
                })
        oracle_crop_preds_all.append(oracle_preds_img)

        # ── 2. Match GT parts to Predicted parts -> compute delta_gt vs delta_pred ──
        used_pred_parts: set[int] = set()
        for gp in gt_parts:
            gp_area = int((gp["mask"] > 0).sum())
            if gp_area == 0:
                continue

            # Collect GT damage unions inside this GT part, grouped by damage type
            gt_dmg_by_type: dict[str, np.ndarray] = {}
            for gd in gt_damages:
                inter_mask = np.logical_and(gd["mask"] > 0, gp["mask"] > 0)
                if int(inter_mask.sum()) == 0:
                    continue
                dt = gd["class_name"]
                if dt not in gt_dmg_by_type:
                    gt_dmg_by_type[dt] = np.zeros((h, w), dtype=bool)
                gt_dmg_by_type[dt] = np.logical_or(gt_dmg_by_type[dt], inter_mask)

            if not gt_dmg_by_type:
                continue

            # Find best matching predicted part of the same class
            best_p_idx = -1
            best_p_iou = 0.0
            for p_idx, pp in enumerate(pred_parts):
                if p_idx in used_pred_parts or pp["class_name"] != gp["class_name"]:
                    continue
                iou_p = mask_iou(gp["mask"], pp["mask"])
                if iou_p > best_p_iou:
                    best_p_iou = iou_p
                    best_p_idx = p_idx

            matched_part = (best_p_idx >= 0 and best_p_iou >= iou_match)
            if matched_part:
                used_pred_parts.add(best_p_idx)
                pp_area = int((pred_parts[best_p_idx]["mask"] > 0).sum())
                pp_dmgs = pred_part_dmg_masks[best_p_idx]
            else:
                pp_area = 0
                pp_dmgs = {}

            for dt, gt_inter_mask in gt_dmg_by_type.items():
                delta_gt = min(100.0, (int(gt_inter_mask.sum()) / gp_area) * 100.0)
                if matched_part and dt in pp_dmgs and pp_area > 0:
                    pred_inter = np.logical_and(pp_dmgs[dt] > 0, pred_parts[best_p_idx]["mask"] > 0)
                    delta_pred = min(100.0, (int(pred_inter.sum()) / pp_area) * 100.0)
                    both_detected = True
                else:
                    delta_pred = 0.0
                    both_detected = False

                entry = {
                    "image": img_path.name,
                    "part": gp["class_name"],
                    "damage_type": dt,
                    "part_iou": round(best_p_iou, 4) if matched_part else 0.0,
                    "matched_part": matched_part,
                    "both_detected": both_detected,
                    "delta_gt": round(delta_gt, 2),
                    "delta_pred": round(delta_pred, 2),
                }
                matched_pairs_incl_misses.append(entry)
                if both_detected:
                    matched_pairs_both_detected.append(entry)

        if idx % 25 == 0 or idx == len(records):
            print(f"[EVAL] Processed {idx}/{len(records)} images...")

    # ── Aggregate Results ──
    domain_shift = {
        "full_image": evaluate_damage_detection(gt_dmgs_all, full_preds_all, iou_match=iou_match),
        "predicted_part_crops": evaluate_damage_detection(gt_dmgs_all, crop_preds_all, iou_match=iou_match),
        "oracle_gt_part_crops": evaluate_damage_detection(gt_dmgs_all, oracle_crop_preds_all, iou_match=iou_match),
    }

    delta_metrics = {
        "matched_both_detected": compute_delta_stats(matched_pairs_both_detected),
        "all_gt_pairs_incl_misses": compute_delta_stats(matched_pairs_incl_misses),
    }

    # ── 3 & 4. Agent A REPAIR/REPLACE Agreement & Threshold Sensitivity (30%, 40%, 50%) ──
    thresholds = [30.0, 40.0, 50.0]
    agent_a_eval: dict[str, Any] = {}

    for label, pair_set in [
        ("matched_both_detected", matched_pairs_both_detected),
        ("all_gt_pairs_incl_misses", matched_pairs_incl_misses),
    ]:
        by_thr: dict[str, Any] = {}
        gt_decisions_by_thr: dict[float, list[str]] = {}
        pred_decisions_by_thr: dict[float, list[str]] = {}

        for thr in thresholds:
            y_gt = [run_agent_a_at_threshold(p["part"], p["damage_type"], p["delta_gt"], thr) for p in pair_set]
            y_pr = [run_agent_a_at_threshold(p["part"], p["damage_type"], p["delta_pred"], thr) for p in pair_set]
            gt_decisions_by_thr[thr] = y_gt
            pred_decisions_by_thr[thr] = y_pr
            by_thr[f"{int(thr)}%"] = compute_binary_agreement(y_gt, y_pr)

        # Sensitivity: how many parts switch REPAIR <-> REPLACE between thresholds
        switches = {}
        for a, b in [(30.0, 40.0), (40.0, 50.0), (30.0, 50.0)]:
            gt_sw = sum(1 for x, y in zip(gt_decisions_by_thr[a], gt_decisions_by_thr[b]) if x != y)
            pr_sw = sum(1 for x, y in zip(pred_decisions_by_thr[a], pred_decisions_by_thr[b]) if x != y)
            n_tot = len(pair_set)
            switches[f"{int(a)}%_to_{int(b)}%"] = {
                "gt_switches": gt_sw,
                "gt_switch_percent": round(gt_sw / n_tot * 100.0, 2) if n_tot else 0.0,
                "pred_switches": pr_sw,
                "pred_switch_percent": round(pr_sw / n_tot * 100.0, 2) if n_tot else 0.0,
            }

        agent_a_eval[label] = {
            "by_threshold": by_thr,
            "threshold_switches": switches,
        }

    return {
        "num_images_evaluated": len(gt_dmgs_all),
        "iou_match_threshold": iou_match,
        "conf_parts": conf_parts,
        "conf_damage": conf_dmg,
        "domain_shift_full_vs_crop": domain_shift,
        "coverage_delta_accuracy": delta_metrics,
        "agent_a_decision_agreement": agent_a_eval,
        "sample_pairs": matched_pairs_incl_misses[:200],
    }


def print_markdown_tables(results: dict[str, Any]) -> None:
    ds = results["domain_shift_full_vs_crop"]
    print("\n### Table 1: Phase 2 (`best.pt`) Domain Shift — Full Image vs. Cropped Part Image\n")
    print("| Evaluation Mode | Precision | Recall | F1 | Mean TP Mask IoU | Mask mAP@50 | Mask mAP@50-95 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for mode_key, label in [
        ("full_image", "Full Image (direct)"),
        ("predicted_part_crops", "Predicted Part Crops (Pipeline)"),
        ("oracle_gt_part_crops", "Oracle GT Part Crops"),
    ]:
        m = ds[mode_key]
        iou_s = f"{m['mean_tp_mask_iou']:.4f}" if m["mean_tp_mask_iou"] is not None else "N/A"
        map50_s = f"{m['map50']:.4f}" if m["map50"] is not None else "N/A"
        map95_s = f"{m['map50_95']:.4f}" if m["map50_95"] is not None else "N/A"
        print(f"| {label} | {m['micro_precision']:.4f} | {m['micro_recall']:.4f} | {m['micro_f1']:.4f} | {iou_s} | {map50_s} | {map95_s} |")

    print("\n### Table 2: Coverage Ratio (δ_pred vs. δ_gt) Accuracy\n")
    print("| Subset | n | MAE (pp) | RMSE (pp) | Median AE (pp) | Pearson r | Spearman ρ |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for sub_key, label in [
        ("matched_both_detected", "Matched (Part & Damage Detected)"),
        ("all_gt_pairs_incl_misses", "All GT Pairs (incl. FN as δ=0)"),
    ]:
        d = results["coverage_delta_accuracy"][sub_key]
        if d.get("n", 0) == 0:
            print(f"| {label} | 0 | N/A | N/A | N/A | N/A | N/A |")
            continue
        print(
            f"| {label} | {d['n']} | {d['mae_pp']:.2f} | {d['rmse_pp']:.2f} | "
            f"{d['median_ae_pp']:.2f} | {d.get('pearson_r', 'N/A')} | {d.get('spearman_rho', 'N/A')} |"
        )

    print("\n### Table 3: Agent A (REPAIR / REPLACE) Agreement & Threshold Sensitivity (30% / 40% / 50%)\n")
    print("| Subset | Threshold | n | Accuracy | F1 (Replace) | Macro F1 | Cohen's κ |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for sub_key, label in [
        ("matched_both_detected", "Matched Both Detected"),
        ("all_gt_pairs_incl_misses", "All GT Pairs"),
    ]:
        by_thr = results["agent_a_decision_agreement"][sub_key]["by_threshold"]
        for thr_lbl in ["30%", "40%", "50%"]:
            t = by_thr[thr_lbl]
            print(
                f"| {label} | {thr_lbl} | {t['n']} | {t.get('accuracy', 'N/A')} | "
                f"{t.get('f1_replace', 'N/A')} | {t.get('macro_f1', 'N/A')} | {t.get('cohens_kappa', 'N/A')} |"
            )

    print("\n### Table 4: Threshold Switching Sensitivity\n")
    print("| Subset | Transition | GT Switches | Pred Switches |")
    print("|---|---|---:|---:|")
    for sub_key, label in [
        ("matched_both_detected", "Matched Both Detected"),
        ("all_gt_pairs_incl_misses", "All GT Pairs"),
    ]:
        sw = results["agent_a_decision_agreement"][sub_key]["threshold_switches"]
        for trans, val in sw.items():
            print(
                f"| {label} | {trans} | {val['gt_switches']} ({val['gt_switch_percent']}%) | "
                f"{val['pred_switches']} ({val['pred_switch_percent']}%) |"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate dual-stage YOLO chain, coverage ratio delta, and Agent A threshold sensitivity.")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Root directory of Humans in the Loop dataset (COCO or YOLO-seg).")
    parser.add_argument("--parts-model", type=Path, default=PROJECT_ROOT / "parts_model.pt", help="Path to Phase 1 parts YOLO model.")
    parser.add_argument("--damage-model", type=Path, default=PROJECT_ROOT / "best.pt", help="Path to Phase 2 damage YOLO model.")
    parser.add_argument("--parts-coco", type=Path, default=None, help="Optional explicit COCO JSON path for parts.")
    parser.add_argument("--damages-coco", type=Path, default=None, help="Optional explicit COCO JSON path for damages.")
    parser.add_argument("--split", type=str, default=None, help="Optional split filter (e.g., test, valid, val).")
    parser.add_argument("--conf-parts", type=float, default=0.25, help="Confidence threshold for parts_model.pt.")
    parser.add_argument("--conf-dmg", type=float, default=0.25, help="Confidence threshold for best.pt.")
    parser.add_argument("--iou-match", type=float, default=0.50, help="Mask IoU threshold for matching predictions to GT.")
    parser.add_argument("--max-images", type=int, default=None, help="Optional limit on number of images.")
    parser.add_argument("--output", type=Path, default=REVISION_DIR / "chain_delta_results.json", help="Output JSON path.")
    args = parser.parse_args()

    if not args.dataset_dir.exists():
        print(f"ERROR: --dataset-dir not found: {args.dataset_dir}", file=sys.stderr)
        return 1
    if not args.parts_model.exists():
        print(f"ERROR: --parts-model not found: {args.parts_model}", file=sys.stderr)
        return 1
    if not args.damage_model.exists():
        print(f"ERROR: --damage-model not found: {args.damage_model}", file=sys.stderr)
        return 1

    from ultralytics import YOLO

    parts_model = YOLO(str(args.parts_model))
    damage_model = YOLO(str(args.damage_model))

    records = load_dataset(
        args.dataset_dir,
        args.parts_coco,
        args.damages_coco,
        getattr(parts_model, "names", {}),
        getattr(damage_model, "names", {}),
        args.split,
    )
    if not records:
        print(f"ERROR: No valid annotated images (parts/damages) found in {args.dataset_dir}", file=sys.stderr)
        return 1

    if args.max_images and args.max_images > 0:
        records = records[: args.max_images]

    print(f"[DATASET] Loaded {len(records)} annotated images from {args.dataset_dir}")
    results = evaluate_dataset(
        records,
        parts_model,
        damage_model,
        conf_parts=args.conf_parts,
        conf_dmg=args.conf_dmg,
        iou_match=args.iou_match,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print_markdown_tables(results)
    print(f"\nSaved full JSON results -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
