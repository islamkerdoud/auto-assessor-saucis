"""
Experiment #3: Dual-Stage Perception Chain & Coverage Ratio (delta) Evaluation
=============================================================================
Evaluates the two-stage YOLO pipeline (Phase 1 parts_model.pt -> Phase 2 best.pt)
and deterministic Agent A (api/agents/classifier.py) on the Humans in the Loop
dataset (or any dataset with both 21-part masks and damage masks in Supervisely,
COCO, or YOLO-seg format). Runs locally or on Google Colab without modifying
api/ or ui/.

Metrics computed (for BOTH all paired images AND strictly held-out val+test
images when --split-json is provided):
  1. Domain Shift (Full Image vs. Cropped Part Image vs. Oracle GT Crop):
     - Shared 3-class (dent, scratch, crack): TP/FP/FN, Precision, Recall, F1,
       Mean TP Mask IoU, Mask mAP@50, Mask mAP@50-95.
     - Class-agnostic (all damage classes): TP/FP/FN, Precision, Recall, F1,
       Mean TP Mask IoU, AP@50, AP@50-95.
     - Canonical 6-class micro & macro mAP metrics.
  2. Coverage Ratio (delta = |M_dmg ∩ M_part| / |M_part| * 100):
     MAE, RMSE, Median AE, signed mean bias (delta_pred - delta_gt),
     median signed error, error SD/IQR, Pearson r, Spearman rho
     (computed for all GT damaged parts with missed=0% AND detected parts only).
  3. Downstream Agent A (REPAIR / REPLACE) Agreement at 30%, 40%, 50%:
     Full 2x2 confusion matrix (TP_replace, FP_replace, FN_replace, TN_repair),
     majority-class ("always REPAIR") accuracy baseline, Accuracy with 95%
     Wilson CI, per-class Precision/Recall/F1 for BOTH REPLACE and REPAIR,
     Macro F1, Cohen's kappa, and GT threshold switches over all GT parts.

Usage (local or Colab):
  python revision_eval/eval_chain_and_delta.py \
      --dataset-dir /path/to/hitl_dataset \
      --parts-model parts_model.pt \
      --damage-model best.pt \
      --split-json phase1_split_80_10_10.json \
      --output chain_delta_results_clean.json
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import sys
import types
import zlib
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


# ─────────────────────────────────────────────────────────────────────────────
# Agent A Classifier Loader (uses api/agents/classifier.py locally, or standalone
# exact replica when running in Google Colab without api/)
# ─────────────────────────────────────────────────────────────────────────────
_EMBEDDED_PARTS_REGISTRY: dict[str, dict[str, Any]] = {
    "front-bumper": {"en": "front bumper", "fr": "pare-chocs avant", "ar": "المصد الأمامي", "size": "medium", "structural": False, "install_cost_dzd": 5000},
    "back-bumper": {"en": "rear bumper", "fr": "pare-chocs arrière", "ar": "المصد الخلفي", "size": "medium", "structural": False, "install_cost_dzd": 5000},
    "front-door": {"en": "front door", "fr": "porte avant", "ar": "باب أمامي", "size": "medium", "structural": False, "install_cost_dzd": 5000},
    "back-door": {"en": "rear door", "fr": "porte arrière", "ar": "باب خلفي", "size": "medium", "structural": False, "install_cost_dzd": 5000},
    "hood": {"en": "hood", "fr": "capot", "ar": "غطاء المحرك", "size": "large", "structural": False, "install_cost_dzd": 6000},
    "trunk": {"en": "trunk lid", "fr": "malle arrière coffre", "ar": "غطاء الصندوق", "size": "medium", "structural": False, "install_cost_dzd": 5000},
    "fender": {"en": "front fender", "fr": "aile avant", "ar": "الجناح الأمامي", "size": "medium", "structural": False, "install_cost_dzd": 4000},
    "quarter-panel": {"en": "quarter panel", "fr": "aile arrière", "ar": "الجناح الخلفي", "size": "large", "structural": True, "install_cost_dzd": 8000},
    "roof": {"en": "roof panel", "fr": "toit", "ar": "سقف السيارة", "size": "large", "structural": True, "install_cost_dzd": 8000},
    "rocker-panel": {"en": "rocker panel", "fr": "bas de caisse", "ar": "العتبة السفلية", "size": "large", "structural": True, "install_cost_dzd": 7000},
    "windshield": {"en": "windshield", "fr": "pare-brise", "ar": "الزجاج الأمامي", "size": "glass", "structural": True, "install_cost_dzd": 4000},
    "back-windshield": {"en": "rear windshield", "fr": "lunette arrière", "ar": "الزجاج الخلفي", "size": "glass", "structural": True, "install_cost_dzd": 4000},
    "front-window": {"en": "front side window", "fr": "vitre avant", "ar": "نافذة أمامية", "size": "glass", "structural": False, "install_cost_dzd": 3000},
    "back-window": {"en": "rear side window", "fr": "vitre arrière", "ar": "نافذة خلفية", "size": "glass", "structural": False, "install_cost_dzd": 3000},
    "headlight": {"en": "headlight", "fr": "phare avant optique", "ar": "المصباح الأمامي", "size": "small", "structural": False, "install_cost_dzd": 2000},
    "tail-light": {"en": "tail light", "fr": "feu arrière optique", "ar": "المصباح الخلفي", "size": "small", "structural": False, "install_cost_dzd": 2000},
    "mirror": {"en": "side mirror", "fr": "rétroviseur", "ar": "مرآة جانبية", "size": "small", "structural": False, "install_cost_dzd": 2000},
    "grille": {"en": "front grille", "fr": "calandre masque avant", "ar": "شبك أمامي", "size": "small", "structural": False, "install_cost_dzd": 2000},
    "license-plate": {"en": "license plate", "fr": "plaque immatriculation", "ar": "لوحة الترقيم", "size": "small", "structural": False, "install_cost_dzd": 1000},
    "front-wheel": {"en": "front wheel and tire", "fr": "jante avant roue pneu", "ar": "عجلة أمامية", "size": "medium", "structural": False, "install_cost_dzd": 3000},
    "back-wheel": {"en": "rear wheel and tire", "fr": "jante arrière roue pneu", "ar": "عجلة خلفية", "size": "medium", "structural": False, "install_cost_dzd": 3000},
}


def _build_standalone_classifier() -> Any:
    """Exact replica of api/agents/classifier.py for standalone Colab execution."""
    mod = types.ModuleType("standalone_classifier")
    reg = dict(_EMBEDDED_PARTS_REGISTRY)
    for cand in [
        REVISION_DIR / "parts_registry.json",
        REVISION_DIR / "supplementary_release" / "parts_registry.json",
        Path.cwd() / "parts_registry.json",
    ]:
        if cand.is_file():
            with open(cand, "r", encoding="utf-8") as f:
                reg = json.load(f)
            break

    mod.PARTS_REGISTRY = reg
    mod.REPLACE_TYPES = {"shatter", "broken_lamp", "flat_tire"}
    mod.REPAIR_TYPES = {"dent", "scratch"}
    mod.REPLACE_COVERAGE_THRESHOLD = 40.0

    def get_part_info(part_name: str) -> dict[str, Any]:
        if part_name in mod.PARTS_REGISTRY:
            return mod.PARTS_REGISTRY[part_name]
        return {
            "en": part_name,
            "fr": part_name,
            "ar": part_name,
            "size": "medium",
            "structural": False,
            "install_cost_dzd": 4000,
        }

    def classify_part(
        part_name: str,
        damage_type: str,
        coverage_percent: float,
        expert_override: str | None = None,
    ) -> dict[str, Any]:
        info = get_part_info(part_name)
        size = info["size"]
        structural = info["structural"]
        install_cost = info["install_cost_dzd"]
        damage_lower = damage_type.lower().strip()

        if damage_lower in mod.REPLACE_TYPES:
            auto_action = "REPLACE"
        elif coverage_percent > mod.REPLACE_COVERAGE_THRESHOLD:
            auto_action = "REPLACE"
        elif damage_lower == "crack":
            auto_action = "REPLACE" if structural else "REPAIR"
        elif damage_lower in mod.REPAIR_TYPES:
            auto_action = "REPAIR"
        else:
            auto_action = "MANUAL_REVIEW"

        warning = None
        override_applied = False
        coverage_for_pricing = coverage_percent
        if expert_override is not None:
            override_upper = expert_override.upper()
            if override_upper != auto_action:
                override_applied = True
                if override_upper == "REPAIR" and coverage_percent > mod.REPLACE_COVERAGE_THRESHOLD:
                    coverage_for_pricing = mod.REPLACE_COVERAGE_THRESHOLD
                    warning = (
                        f"Expert override: original coverage {coverage_percent:.1f}% exceeds "
                        f"repair threshold ({mod.REPLACE_COVERAGE_THRESHOLD}%)."
                    )
                elif override_upper == "REPLACE" and coverage_percent <= 15:
                    warning = f"Expert override: coverage is only {coverage_percent:.1f}%."
                auto_action = override_upper

        return {
            "action": auto_action,
            "coverage_for_pricing": coverage_for_pricing,
            "size_category": size,
            "structural": structural,
            "install_cost_dzd": install_cost,
            "warning": warning,
            "override_applied": override_applied,
        }

    mod.get_part_info = get_part_info
    mod.classify_part = classify_part
    return mod


try:
    import api.agents.classifier as classifier  # noqa: E402
except ImportError:
    classifier = _build_standalone_classifier()


# 21 canonical part classes from api/config/parts_registry.json
CANONICAL_PARTS = set(classifier.PARTS_REGISTRY.keys())

# 6 canonical damage classes from api/vision/yolo_pipeline.py
CANONICAL_DAMAGES = {"dent", "scratch", "crack", "shatter", "broken_lamp", "flat_tire"}

# 3 damage classes directly shared between Humans in the Loop and CarDD
SHARED_3_DAMAGES = {"dent", "scratch", "crack"}

# Contextual glass/lamp parts for optional HITL "broken part" mapping
GLASS_PARTS = {"windshield", "back-windshield", "front-window", "back-window"}
LAMP_PARTS = {"headlight", "tail-light"}

# Normalization aliases for COCO/YOLO/Supervisely class names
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
    "dented": "dent",
    "scratch": "scratch",
    "scratched": "scratch",
    "crack": "crack",
    "cracked": "crack",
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


def _is_broken_part_label(raw: str) -> bool:
    s = raw.strip().lower().replace("-", "_").replace(" ", "_")
    return s in {"broken_part", "brokenpart"}


# ─────────────────────────────────────────────────────────────────────────────
# Annotation Loaders (COCO JSON, Supervisely JSON, & YOLO-seg)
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


def supervisely_obj_to_mask(obj: dict[str, Any], h: int, w: int) -> np.ndarray:
    """Decode a Supervisely object (polygon, rectangle, or bitmap) into binary mask (0/1)."""
    mask = np.zeros((h, w), dtype=np.uint8)
    geom = str(obj.get("geometryType", "")).lower()
    if geom == "polygon":
        pts_dict = obj.get("points") or {}
        ext = pts_dict.get("exterior") or []
        if len(ext) >= 3:
            ext_arr = np.round(np.array(ext, dtype=np.float32)).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(mask, [ext_arr], 1)
            for hole in pts_dict.get("interior") or []:
                if len(hole) >= 3:
                    hole_arr = np.round(np.array(hole, dtype=np.float32)).astype(np.int32).reshape(-1, 1, 2)
                    cv2.fillPoly(mask, [hole_arr], 0)
    elif geom == "rectangle":
        ext = (obj.get("points") or {}).get("exterior") or []
        if len(ext) == 2:
            x1, y1 = int(round(ext[0][0])), int(round(ext[0][1]))
            x2, y2 = int(round(ext[1][0])), int(round(ext[1][1]))
            x1, x2 = max(0, min(x1, x2)), min(w, max(x1, x2))
            y1, y2 = max(0, min(y1, y2)), min(h, max(y1, y2))
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = 1
    elif geom == "bitmap":
        bmp = obj.get("bitmap") or {}
        data_b64 = bmp.get("data")
        origin = bmp.get("origin") or [0, 0]
        if data_b64:
            raw_bytes = zlib.decompress(base64.b64decode(data_b64))
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            patch = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
            if patch is not None:
                if patch.ndim == 3:
                    patch = patch[:, :, -1]
                ph, pw = patch.shape[:2]
                ox, oy = int(origin[0]), int(origin[1])
                y1, y2 = max(0, oy), min(h, oy + ph)
                x1, x2 = max(0, ox), min(w, ox + pw)
                if y2 > y1 and x2 > x1:
                    mask[y1:y2, x1:x2] = (patch[y1 - oy : y2 - oy, x1 - ox : x2 - ox] > 0).astype(np.uint8)
    return mask


def find_image_file(base_dir: Path, file_name: str, dataset_dir: Path) -> Path | None:
    candidates = [
        base_dir / file_name,
        base_dir / "images" / file_name,
        base_dir / "img" / file_name,
        base_dir.parent / "img" / file_name,
        base_dir / Path(file_name).name,
        base_dir / "images" / Path(file_name).name,
        base_dir / "img" / Path(file_name).name,
        base_dir.parent / "img" / Path(file_name).name,
        dataset_dir / file_name,
        dataset_dir / "images" / Path(file_name).name,
    ]
    for c in candidates:
        if c.is_file():
            return c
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
      { "image_path": Path, "width": int, "height": int,
        "parts": [...], "damages": [...], "all_damages_raw": [...] }
    """
    records: dict[str, dict[str, Any]] = {}

    for jp in json_paths:
        try:
            with open(jp, "r", encoding="utf-8") as f:
                coco = json.load(f)
        except Exception:
            continue
        if not isinstance(coco, dict) or "images" not in coco or "annotations" not in coco:
            continue

        cat_map = {c["id"]: c["name"] for c in coco.get("categories", [])}
        img_map = {im["id"]: im for im in coco.get("images", [])}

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
                    "all_damages_raw": [],
                }

        for ann in coco.get("annotations", []):
            im_id = ann.get("image_id")
            if im_id not in img_id_to_key:
                continue
            rec = records[img_id_to_key[im_id]]
            raw_cat = str(cat_map.get(ann.get("category_id"), ""))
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
                raw_norm = d_name if d_name is not None else raw_cat.strip().lower().replace(" ", "_")
                rec["all_damages_raw"].append({
                    "class_name": raw_norm,
                    "raw_class": raw_cat,
                    "canonical_class": d_name,
                    "mask": mask,
                })
                if d_name is not None:
                    rec["damages"].append({"class_name": d_name, "mask": mask})

    return records


def parse_supervisely_dataset(
    dataset_dir: Path,
    split: str | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Native loader for Humans in the Loop Kaggle Supervisely format
    (e.g., 'Car parts dataset/File1/{img,ann}' and 'Car damages dataset/File1/{img,ann}').
    Merges part and damage annotations across folders by image filename.
    """
    records: dict[str, dict[str, Any]] = {}
    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    # Build quick filename -> Path index for images under dataset_dir
    img_by_lower: dict[str, Path] = {}
    for p in dataset_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in img_exts:
            img_by_lower.setdefault(p.name.lower(), p)

    ann_files = sorted(dataset_dir.rglob("*.json"))
    if split:
        filtered = [a for a in ann_files if split.lower() in str(a).lower()]
        if filtered:
            ann_files = filtered

    for ann_path in ann_files:
        if ann_path.name.lower() == "meta.json":
            continue
        try:
            with open(ann_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue
        if not isinstance(data, dict) or "objects" not in data or "size" not in data:
            continue

        # Supervisely names annotation files "<image_filename>.json"
        img_name = ann_path.name[:-5] if ann_path.name.lower().endswith(".json") else ann_path.stem
        img_path = None
        for cand in [
            ann_path.parent.parent / "img" / img_name,
            ann_path.parent.parent / "images" / img_name,
            ann_path.parent / img_name,
        ]:
            if cand.is_file():
                img_path = cand
                break
        if img_path is None:
            img_path = img_by_lower.get(img_name.lower())
        if img_path is None:
            continue

        h = int((data.get("size") or {}).get("height") or 0)
        w = int((data.get("size") or {}).get("width") or 0)
        if h == 0 or w == 0:
            with Image.open(img_path) as pil_im:
                w, h = pil_im.size

        path_lower = str(ann_path).lower()
        is_damages_only_branch = ("damage" in path_lower and "part" not in path_lower)
        is_parts_only_branch = ("part" in path_lower and "damage" not in path_lower)

        key = img_path.name.lower()
        if key not in records:
            records[key] = {
                "image_path": img_path,
                "width": w,
                "height": h,
                "parts": [],
                "damages": [],
                "all_damages_raw": [],
            }
        rec = records[key]
        rec_h, rec_w = rec["height"], rec["width"]

        for obj in data.get("objects", []):
            raw_cat = str(obj.get("classTitle", ""))
            mask = supervisely_obj_to_mask(obj, h, w)
            if h != rec_h or w != rec_w:
                mask = cv2.resize(mask, (rec_w, rec_h), interpolation=cv2.INTER_NEAREST)
            if int(mask.sum()) == 0:
                continue

            if not is_damages_only_branch:
                p_name = normalize_part_name(raw_cat)
                if p_name is not None:
                    rec["parts"].append({"class_name": p_name, "mask": mask})
                    continue

            if not is_parts_only_branch:
                d_name = normalize_damage_name(raw_cat)
                raw_norm = d_name if d_name is not None else raw_cat.strip().lower().replace(" ", "_")
                rec["all_damages_raw"].append({
                    "class_name": raw_norm,
                    "raw_class": raw_cat,
                    "canonical_class": d_name,
                    "mask": mask,
                })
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
            key = img_path.stem
            if key not in records:
                records[key] = {
                    "image_path": img_path,
                    "width": w,
                    "height": h,
                    "parts": [],
                    "damages": [],
                    "all_damages_raw": [],
                }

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
                    raw_norm = dn if dn is not None else raw_name.strip().lower().replace(" ", "_")
                    records[key]["all_damages_raw"].append({
                        "class_name": raw_norm,
                        "raw_class": raw_name,
                        "canonical_class": dn,
                        "mask": mask,
                    })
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


def _apply_contextual_broken_part(records: list[dict[str, Any]]) -> int:
    """
    For HITL 'Broken part' annotations overlapping glass or lamp GT parts,
    add a contextual canonical damage entry ('shatter' on glass, 'broken_lamp'
    on lamp) so part-level Agent A safety rules are evaluated faithfully.
    Does NOT modify shared_3class (dent/scratch/crack) or all_damages_raw counts.
    """
    added = 0
    for rec in records:
        if not rec["parts"] or not rec.get("all_damages_raw"):
            continue
        for raw_d in rec["all_damages_raw"]:
            if raw_d.get("canonical_class") is not None:
                continue
            if not _is_broken_part_label(raw_d.get("raw_class", "")):
                continue
            d_mask = raw_d["mask"] > 0
            best_label = None
            best_overlap = 0
            for gp in rec["parts"]:
                p_cls = gp["class_name"]
                if p_cls not in GLASS_PARTS and p_cls not in LAMP_PARTS:
                    continue
                ov = int(np.logical_and(d_mask, gp["mask"] > 0).sum())
                if ov > best_overlap:
                    best_overlap = ov
                    best_label = "shatter" if p_cls in GLASS_PARTS else "broken_lamp"
            if best_label is not None and best_overlap > 0:
                rec["damages"].append({"class_name": best_label, "mask": raw_d["mask"]})
                added += 1
    return added


def load_dataset(
    dataset_dir: Path,
    parts_coco: Path | None,
    damages_coco: Path | None,
    parts_model_names: dict[int, str],
    damage_model_names: dict[int, str],
    split: str | None,
    contextual_broken_part: bool = True,
) -> list[dict[str, Any]]:
    if parts_coco or damages_coco:
        merged: dict[str, dict[str, Any]] = {}
        name_to_key: dict[str, str] = {}
        if parts_coco:
            merged = parse_coco_annotations([parts_coco], dataset_dir, role_filter="parts")
            for k, v in merged.items():
                name_to_key[v["image_path"].name.lower()] = k
        if damages_coco:
            d_recs = parse_coco_annotations([damages_coco], dataset_dir, role_filter="damages")
            for k, v in d_recs.items():
                target_k = k if k in merged else name_to_key.get(v["image_path"].name.lower())
                if target_k is not None:
                    merged[target_k]["damages"].extend(v["damages"])
                    merged[target_k]["all_damages_raw"].extend(v["all_damages_raw"])
                else:
                    merged[k] = v
        dataset = list(merged.values())
    else:
        all_jsons = sorted(dataset_dir.rglob("*.json"))
        if split:
            split_jsons = [j for j in all_jsons if split.lower() in str(j).lower()]
            if split_jsons:
                all_jsons = split_jsons

        merged_coco = parse_coco_annotations(all_jsons, dataset_dir) if all_jsons else {}
        if merged_coco:
            dataset = list(merged_coco.values())
        else:
            sly_recs = parse_supervisely_dataset(dataset_dir, split=split)
            if sly_recs:
                dataset = list(sly_recs.values())
            else:
                yolo_recs = parse_yolo_seg_dataset(dataset_dir, parts_model_names, damage_model_names, split)
                dataset = list(yolo_recs.values())

    for r in dataset:
        if not r.get("all_damages_raw") and r.get("damages"):
            r["all_damages_raw"] = [
                {
                    "class_name": d["class_name"],
                    "raw_class": d["class_name"],
                    "canonical_class": d["class_name"],
                    "mask": d["mask"],
                }
                for d in r["damages"]
            ]

    if contextual_broken_part:
        n_ctx = _apply_contextual_broken_part(dataset)
        if n_ctx > 0:
            print(f"[DATASET] Mapped {n_ctx} contextual 'broken part' annotations on glass/lamp parts.")

    paired_canonical = [r for r in dataset if r["parts"] and r["damages"]]
    paired_any = [r for r in dataset if r["parts"] and (r["damages"] or r["all_damages_raw"])]
    if paired_canonical:
        print(
            f"[DATASET] Loaded {len(dataset)} total images | "
            f"{len(paired_any)} paired (any damage) | "
            f"{len(paired_canonical)} paired with canonical/shared damages."
        )
        return paired_canonical
    if paired_any:
        print(f"[DATASET] Loaded {len(dataset)} total images | {len(paired_any)} paired (parts + raw damages).")
        return paired_any

    return [r for r in dataset if r["parts"] or r["damages"] or r["all_damages_raw"]]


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

    mrec = np.concatenate(([0.0], rec, [1.0]))
    mprec = np.concatenate(([1.0], prec, [0.0]))
    for i in range(len(mprec) - 2, -1, -1):
        mprec[i] = max(mprec[i], mprec[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mprec[idx + 1]))


def evaluate_class_agnostic_detection(
    gt_per_image: list[list[dict[str, Any]]],
    pred_per_image: list[list[dict[str, Any]]],
    iou_match: float = 0.50,
) -> dict[str, Any]:
    """Class-agnostic greedy 1-to-1 mask matching across ALL damage masks."""
    iou_thresholds = [round(0.50 + 0.05 * k, 2) for k in range(10)]
    if iou_match not in iou_thresholds:
        iou_thresholds = sorted(set(iou_thresholds + [round(iou_match, 2)]))

    gt_count = sum(len(imgs) for imgs in gt_per_image)
    all_preds = []
    for img_idx, preds in enumerate(pred_per_image):
        for p in preds:
            all_preds.append((p["conf"], img_idx, p["mask"]))
    all_preds.sort(key=lambda x: x[0], reverse=True)

    aps_by_thr: dict[float, float] = {}
    tp_match = 0
    fp_match = 0
    tp_ious: list[float] = []

    for thr in iou_thresholds:
        matched_gt = [set() for _ in gt_per_image]
        tp_arr = np.zeros(len(all_preds), dtype=np.float64)
        fp_arr = np.zeros(len(all_preds), dtype=np.float64)

        for p_idx, (_conf, img_idx, p_mask) in enumerate(all_preds):
            best_iou = 0.0
            best_g_idx = -1
            for g_idx, g in enumerate(gt_per_image[img_idx]):
                if g_idx in matched_gt[img_idx]:
                    continue
                iou_val = mask_iou(p_mask, g["mask"])
                if iou_val > best_iou:
                    best_iou = iou_val
                    best_g_idx = g_idx

            if best_iou >= thr and best_g_idx >= 0:
                matched_gt[img_idx].add(best_g_idx)
                tp_arr[p_idx] = 1.0
                if thr == round(iou_match, 2):
                    tp_ious.append(best_iou)
            else:
                fp_arr[p_idx] = 1.0

        aps_by_thr[thr] = compute_ap_from_pr(tp_arr, fp_arr, gt_count)
        if thr == round(iou_match, 2):
            tp_match = int(tp_arr.sum())
            fp_match = int(fp_arr.sum())

    fn_match = gt_count - tp_match
    prec = tp_match / (tp_match + fp_match) if (tp_match + fp_match) > 0 else 0.0
    rec = tp_match / gt_count if gt_count > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    std_thrs = [round(0.50 + 0.05 * k, 2) for k in range(10)]
    valid_aps = [aps_by_thr[t] for t in std_thrs if t in aps_by_thr and not math.isnan(aps_by_thr[t])]
    ap50 = aps_by_thr.get(0.50, float("nan"))
    ap50_95 = float(np.mean(valid_aps)) if valid_aps else float("nan")

    return {
        "gt_count": gt_count,
        "pred_count": len(all_preds),
        "tp": tp_match,
        "fp": fp_match,
        "fn": fn_match,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "mean_tp_mask_iou": round(float(np.mean(tp_ious)), 4) if tp_ious else None,
        "ap50": round(ap50, 4) if not math.isnan(ap50) else None,
        "ap50_95": round(ap50_95, 4) if not math.isnan(ap50_95) else None,
    }


def _evaluate_class_subset(
    gt_per_image: list[list[dict[str, Any]]],
    pred_per_image: list[list[dict[str, Any]]],
    classes: list[str],
    iou_match: float = 0.50,
) -> dict[str, Any]:
    """Compute micro Precision/Recall/F1, Mean TP IoU, Mask mAP@50, and Mask mAP@50-95 over a class set."""
    iou_thresholds = [round(0.50 + 0.05 * k, 2) for k in range(10)]
    if iou_match not in iou_thresholds:
        iou_thresholds = sorted(set(iou_thresholds + [round(iou_match, 2)]))

    per_class: dict[str, Any] = {}
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_gt = 0
    total_pred = 0
    all_tp_ious: list[float] = []

    for cls in classes:
        cls_gt_count = sum(sum(1 for g in imgs if g["class_name"] == cls) for imgs in gt_per_image)
        cls_preds = []
        for img_idx, preds in enumerate(pred_per_image):
            for p in preds:
                if p["class_name"] == cls:
                    cls_preds.append((p["conf"], img_idx, p["mask"]))
        cls_preds.sort(key=lambda x: x[0], reverse=True)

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
                    if thr == round(iou_match, 2):
                        cls_ious_50.append(best_iou)
                else:
                    fp_arr[p_idx] = 1.0

            aps_by_thr[thr] = compute_ap_from_pr(tp_arr, fp_arr, cls_gt_count)
            if thr == round(iou_match, 2):
                tp_50 = int(tp_arr.sum())
                fp_50 = int(fp_arr.sum())

        fn_50 = cls_gt_count - tp_50
        prec = tp_50 / (tp_50 + fp_50) if (tp_50 + fp_50) > 0 else 0.0
        rec = tp_50 / cls_gt_count if cls_gt_count > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        std_thrs = [round(0.50 + 0.05 * k, 2) for k in range(10)]
        valid_aps = [aps_by_thr[t] for t in std_thrs if t in aps_by_thr and not math.isnan(aps_by_thr[t])]
        ap50 = aps_by_thr.get(0.50, float("nan"))
        ap50_95 = float(np.mean(valid_aps)) if valid_aps else float("nan")

        total_tp += tp_50
        total_fp += fp_50
        total_fn += fn_50
        total_gt += cls_gt_count
        total_pred += len(cls_preds)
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
        "gt_count": total_gt,
        "pred_count": total_pred,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": round(micro_p, 4),
        "recall": round(micro_r, 4),
        "f1": round(micro_f1, 4),
        "micro_precision": round(micro_p, 4),
        "micro_recall": round(micro_r, 4),
        "micro_f1": round(micro_f1, 4),
        "mean_tp_mask_iou": round(float(np.mean(all_tp_ious)), 4) if all_tp_ious else None,
        "map50": round(float(np.mean(ap50_vals)), 4) if ap50_vals else None,
        "map50_95": round(float(np.mean(ap50_95_vals)), 4) if ap50_95_vals else None,
        "per_class": per_class,
    }


def evaluate_damage_detection(
    gt_per_image: list[list[dict[str, Any]]],
    pred_per_image: list[list[dict[str, Any]]],
    iou_match: float = 0.50,
    gt_all_raw_per_image: list[list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """
    Compute full damage detection evaluation:
      - Canonical 6-class metrics (top-level keys for backward compatibility)
      - shared_3class (dent, scratch, crack only)
      - class_agnostic_all (all raw GT damage masks vs all predicted masks)
    """
    res_6 = _evaluate_class_subset(gt_per_image, pred_per_image, sorted(CANONICAL_DAMAGES), iou_match=iou_match)
    res_3 = _evaluate_class_subset(gt_per_image, pred_per_image, sorted(SHARED_3_DAMAGES), iou_match=iou_match)
    gt_raw = gt_all_raw_per_image if gt_all_raw_per_image is not None else gt_per_image
    res_agn = evaluate_class_agnostic_detection(gt_raw, pred_per_image, iou_match=iou_match)

    res_6["shared_3class"] = res_3
    res_6["class_agnostic_all"] = res_agn
    return res_6


# ─────────────────────────────────────────────────────────────────────────────
# Agent A Classification Metrics, Wilson CI & Threshold Sensitivity
# ─────────────────────────────────────────────────────────────────────────────
def run_agent_a_at_threshold(part: str, dmg_type: str, delta: float, threshold: float) -> str:
    orig_thr = classifier.REPLACE_COVERAGE_THRESHOLD
    try:
        classifier.REPLACE_COVERAGE_THRESHOLD = threshold
        res = classifier.classify_part(part, dmg_type, delta)
        return str(res["action"])
    finally:
        classifier.REPLACE_COVERAGE_THRESHOLD = orig_thr


def _select_dominant_damage_type(part: str, dmg_masks_by_type: dict[str, np.ndarray]) -> str:
    """
    Select dominant damage type on a part for part-level Agent A evaluation:
    1. Safety REPLACE types (shatter, broken_lamp, flat_tire) prioritized by area;
    2. Crack on structural parts;
    3. Largest damage pixel area otherwise.
    """
    info = classifier.get_part_info(part)
    structural = bool(info.get("structural", False))
    replace_types = set(getattr(classifier, "REPLACE_TYPES", {"shatter", "broken_lamp", "flat_tire"}))

    def _priority(item: tuple[str, np.ndarray]) -> tuple[int, int]:
        dt, mask = item
        area = int((mask > 0).sum())
        if dt in replace_types:
            tier = 3
        elif dt == "crack" and structural:
            tier = 2
        else:
            tier = 1
        return (tier, area)

    best_dt, _ = max(dmg_masks_by_type.items(), key=_priority)
    return best_dt


def wilson_95ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Exact Wilson score 95% confidence interval for a binomial proportion k/n."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def compute_binary_agreement(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    """
    Compute complete REPAIR vs REPLACE binary agreement:
      - Full 2x2 confusion matrix (TP_replace, FP_replace, FN_replace, TN_repair)
      - Majority-class ("always REPAIR") accuracy baseline
      - Accuracy with 95% Wilson CI
      - Per-class Precision, Recall, F1 for BOTH REPLACE and REPAIR
      - Macro F1 and Cohen's kappa
    """
    pairs = [(t, p) for t, p in zip(y_true, y_pred) if t in ("REPAIR", "REPLACE") and p in ("REPAIR", "REPLACE")]
    n = len(pairs)
    if n == 0:
        return {
            "n": 0,
            "gt_replace_count": 0,
            "gt_repair_count": 0,
            "pred_replace_count": 0,
            "pred_repair_count": 0,
            "accuracy": None,
            "accuracy_wilson_95ci": None,
            "always_repair_accuracy": None,
            "majority_class_label": None,
            "majority_class_accuracy": None,
            "precision_replace": None,
            "recall_replace": None,
            "f1_replace": None,
            "precision_repair": None,
            "recall_repair": None,
            "f1_repair": None,
            "macro_f1": None,
            "cohens_kappa": None,
            "confusion_matrix": {
                "TP_replace": 0,
                "FP_replace": 0,
                "FN_replace": 0,
                "TN_repair": 0,
                "gt_REPLACE_pred_REPLACE": 0,
                "gt_REPAIR_pred_REPLACE": 0,
                "gt_REPLACE_pred_REPAIR": 0,
                "gt_REPAIR_pred_REPAIR": 0,
            },
        }

    tp = sum(1 for t, p in pairs if t == "REPLACE" and p == "REPLACE")
    tn = sum(1 for t, p in pairs if t == "REPAIR" and p == "REPAIR")
    fp = sum(1 for t, p in pairs if t == "REPAIR" and p == "REPLACE")
    fn = sum(1 for t, p in pairs if t == "REPLACE" and p == "REPAIR")

    gt_replace = tp + fn
    gt_repair = tn + fp
    pred_replace = tp + fp
    pred_repair = tn + fn

    acc = (tp + tn) / n
    ci_lo, ci_hi = wilson_95ci(tp + tn, n)
    always_repair_acc = gt_repair / n
    maj_label = "REPAIR" if gt_repair >= gt_replace else "REPLACE"
    maj_acc = max(gt_repair, gt_replace) / n

    prec_rep = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec_rep = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_rep = (2 * prec_rep * rec_rep / (prec_rep + rec_rep)) if (prec_rep + rec_rep) > 0 else 0.0

    prec_rpr = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    rec_rpr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1_rpr = (2 * prec_rpr * rec_rpr / (prec_rpr + rec_rpr)) if (prec_rpr + rec_rpr) > 0 else 0.0
    macro_f1 = (f1_rep + f1_rpr) / 2.0

    p_yes_gt = gt_replace / n
    p_yes_pr = pred_replace / n
    p_no_gt = gt_repair / n
    p_no_pr = pred_repair / n
    p_e = p_yes_gt * p_yes_pr + p_no_gt * p_no_pr
    kappa = (acc - p_e) / (1.0 - p_e) if (1.0 - p_e) > 1e-12 else 1.0

    return {
        "n": n,
        "gt_replace_count": gt_replace,
        "gt_repair_count": gt_repair,
        "pred_replace_count": pred_replace,
        "pred_repair_count": pred_repair,
        "accuracy": round(acc, 4),
        "accuracy_wilson_95ci": [round(ci_lo, 4), round(ci_hi, 4)],
        "always_repair_accuracy": round(always_repair_acc, 4),
        "majority_class_label": maj_label,
        "majority_class_accuracy": round(maj_acc, 4),
        "precision_replace": round(prec_rep, 4),
        "recall_replace": round(rec_rep, 4),
        "f1_replace": round(f1_rep, 4),
        "precision_repair": round(prec_rpr, 4),
        "recall_repair": round(rec_rpr, 4),
        "f1_repair": round(f1_rpr, 4),
        "macro_f1": round(macro_f1, 4),
        "cohens_kappa": round(kappa, 4),
        "confusion_matrix": {
            "TP_replace": tp,
            "FP_replace": fp,
            "FN_replace": fn,
            "TN_repair": tn,
            "gt_REPLACE_pred_REPLACE": tp,
            "gt_REPAIR_pred_REPLACE": fp,
            "gt_REPLACE_pred_REPAIR": fn,
            "gt_REPAIR_pred_REPAIR": tn,
        },
    }


def compute_delta_stats(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute unsigned & signed coverage-ratio delta error statistics + correlations."""
    if not pairs:
        return {"n": 0}
    gt = np.array([p["delta_gt"] for p in pairs], dtype=float)
    pr = np.array([p["delta_pred"] for p in pairs], dtype=float)
    err = pr - gt  # signed error: delta_pred - delta_gt
    abs_err = np.abs(err)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    med_ae = float(np.median(abs_err))
    signed_bias = float(np.mean(err))
    med_signed = float(np.median(err))
    signed_sd = float(np.std(err, ddof=1)) if len(pairs) > 1 else 0.0
    q25, q75 = np.percentile(err, [25.0, 75.0])
    signed_iqr = float(q75 - q25)
    abs_sd = float(np.std(abs_err, ddof=1)) if len(pairs) > 1 else 0.0
    abs_q25, abs_q75 = np.percentile(abs_err, [25.0, 75.0])
    abs_iqr = float(abs_q75 - abs_q25)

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
        "signed_mean_bias_pp": round(signed_bias, 2),
        "median_signed_error_pp": round(med_signed, 2),
        "signed_error_sd_pp": round(signed_sd, 2),
        "signed_error_q25_pp": round(float(q25), 2),
        "signed_error_q75_pp": round(float(q75), 2),
        "signed_error_iqr_pp": round(signed_iqr, 2),
        "abs_error_sd_pp": round(abs_sd, 2),
        "abs_error_iqr_pp": round(abs_iqr, 2),
        "pearson_r": round(pearson_r, 4) if not math.isnan(pearson_r) else None,
        "pearson_p": round(pearson_p, 6) if not math.isnan(pearson_p) else None,
        "spearman_rho": round(spearman_r, 4) if not math.isnan(spearman_r) else None,
        "spearman_p": round(spearman_p, 6) if not math.isnan(spearman_p) else None,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Subset Aggregation & Core Evaluation Runner
# ─────────────────────────────────────────────────────────────────────────────
def _eval_agent_a_subset(
    records_list: list[dict[str, Any]],
    thresholds: list[float],
    use_pred_damage_type: bool = True,
) -> dict[str, Any]:
    """Evaluate Agent A binary agreement and threshold switching across 30%, 40%, 50%."""
    by_thr: dict[str, Any] = {}
    gt_decisions_by_thr: dict[float, list[str]] = {}
    pred_decisions_by_thr: dict[float, list[str]] = {}

    for thr in thresholds:
        y_gt: list[str] = []
        y_pr: list[str] = []
        for p in records_list:
            gt_dt = p.get("gt_damage_type") or p["damage_type"]
            y_gt.append(run_agent_a_at_threshold(p["part"], gt_dt, p["delta_gt"], thr))

            if use_pred_damage_type:
                pr_dt = p.get("pred_damage_type")
                if pr_dt is None:
                    # Undetected part/damage -> defaults to REPAIR (0% damage detected)
                    y_pr.append("REPAIR")
                else:
                    y_pr.append(run_agent_a_at_threshold(p["part"], pr_dt, p["delta_pred"], thr))
            else:
                y_pr.append(run_agent_a_at_threshold(p["part"], gt_dt, p["delta_pred"], thr))

        gt_decisions_by_thr[thr] = y_gt
        pred_decisions_by_thr[thr] = y_pr
        by_thr[f"{int(thr)}%"] = compute_binary_agreement(y_gt, y_pr)

    switches = {}
    n_tot = len(records_list)
    for a, b in [(30.0, 40.0), (40.0, 50.0), (30.0, 50.0)]:
        gt_sw = sum(1 for x, y in zip(gt_decisions_by_thr[a], gt_decisions_by_thr[b]) if x != y)
        pr_sw = sum(1 for x, y in zip(pred_decisions_by_thr[a], pred_decisions_by_thr[b]) if x != y)
        switches[f"{int(a)}%_to_{int(b)}%"] = {
            "n_total": n_tot,
            "gt_switches": gt_sw,
            "gt_switch_percent": round(gt_sw / n_tot * 100.0, 2) if n_tot else 0.0,
            "pred_switches": pr_sw,
            "pred_switch_percent": round(pr_sw / n_tot * 100.0, 2) if n_tot else 0.0,
        }

    return {
        "by_threshold": by_thr,
        "threshold_switches": switches,
    }


def aggregate_evaluation_subset(
    per_image_outputs: list[dict[str, Any]],
    iou_match: float = 0.50,
    include_samples: bool = True,
) -> dict[str, Any]:
    """Aggregate detection, coverage ratio delta, and Agent A metrics for any subset of images."""
    gt_dmgs_all = [x["gt_damages"] for x in per_image_outputs]
    gt_raw_all = [x["gt_all_damages_raw"] for x in per_image_outputs]
    full_preds_all = [x["full_preds"] for x in per_image_outputs]
    crop_preds_all = [x["crop_preds"] for x in per_image_outputs]
    oracle_preds_all = [x["oracle_preds"] for x in per_image_outputs]

    all_gt_parts = [p for x in per_image_outputs for p in x["part_level_entries"]]
    detected_parts = [p for p in all_gt_parts if p["detected_part"]]

    all_pairs = [p for x in per_image_outputs for p in x["pair_level_entries"]]
    both_detected_pairs = [p for p in all_pairs if p["both_detected"]]

    domain_shift = {
        "full_image": evaluate_damage_detection(
            gt_dmgs_all, full_preds_all, iou_match=iou_match, gt_all_raw_per_image=gt_raw_all
        ),
        "predicted_part_crops": evaluate_damage_detection(
            gt_dmgs_all, crop_preds_all, iou_match=iou_match, gt_all_raw_per_image=gt_raw_all
        ),
        "oracle_gt_part_crops": evaluate_damage_detection(
            gt_dmgs_all, oracle_preds_all, iou_match=iou_match, gt_all_raw_per_image=gt_raw_all
        ),
    }

    delta_metrics = {
        "all_gt_damaged_parts": compute_delta_stats(all_gt_parts),
        "detected_damaged_parts": compute_delta_stats(detected_parts),
        "matched_both_detected": compute_delta_stats(both_detected_pairs),
        "all_gt_pairs_incl_misses": compute_delta_stats(all_pairs),
    }

    thresholds = [30.0, 40.0, 50.0]
    agent_a_eval = {
        "detected_damaged_parts": _eval_agent_a_subset(detected_parts, thresholds, use_pred_damage_type=True),
        "all_gt_damaged_parts": _eval_agent_a_subset(all_gt_parts, thresholds, use_pred_damage_type=True),
        "matched_both_detected": _eval_agent_a_subset(both_detected_pairs, thresholds, use_pred_damage_type=False),
        "all_gt_pairs_incl_misses": _eval_agent_a_subset(all_pairs, thresholds, use_pred_damage_type=False),
    }

    gt_3class_count = sum(
        sum(1 for g in imgs if g["class_name"] in SHARED_3_DAMAGES) for imgs in gt_dmgs_all
    )
    gt_all_raw_count = sum(len(imgs) for imgs in gt_raw_all)

    out: dict[str, Any] = {
        "num_images": len(per_image_outputs),
        "num_gt_damaged_parts": len(all_gt_parts),
        "num_detected_damaged_parts": len(detected_parts),
        "num_gt_3class_masks": gt_3class_count,
        "num_gt_all_class_masks": gt_all_raw_count,
        "domain_shift_full_vs_crop": domain_shift,
        "coverage_delta_accuracy": delta_metrics,
        "agent_a_decision_agreement": agent_a_eval,
    }
    if include_samples:
        out["sample_part_entries"] = all_gt_parts[:200]
        out["sample_pairs"] = all_pairs[:200]
    return out


def _load_split_membership(split_json_path: Path) -> tuple[dict[str, set[str]], dict[str, Any]]:
    """Load train / val / test filename sets from a Phase 1 split JSON (e.g., phase1_split_80_10_10.json)."""
    with open(split_json_path, "r", encoding="utf-8") as f:
        split_data = json.load(f)

    sets_lower: dict[str, set[str]] = {}
    sets_stem: dict[str, set[str]] = {}
    for key in ("train", "val", "test"):
        names = split_data.get(key) or []
        sets_lower[key] = {Path(str(n)).name.lower() for n in names}
        sets_stem[key] = {Path(str(n)).stem.lower() for n in names}
    return sets_lower, {"raw_counts": split_data.get("counts"), "seed": split_data.get("seed"), "stems": sets_stem}


def evaluate_dataset(
    records: list[dict[str, Any]],
    parts_model: Any,
    damage_model: Any,
    conf_parts: float,
    conf_dmg: float,
    iou_match: float,
    split_json: Path | None = None,
) -> dict[str, Any]:
    per_image_outputs: list[dict[str, Any]] = []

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
        gt_all_raw = rec.get("all_damages_raw") or gt_damages

        # ── 1A. Phase 2 best.pt directly on FULL image ──
        res_full = damage_model(str(img_path), conf=conf_dmg, verbose=False)[0]
        full_preds = extract_yolo_predictions(res_full, h, w, normalize_damage_name)

        # ── 1B. Phase 1 parts_model.pt -> Phase 2 best.pt on PREDICTED part crops ──
        res_parts = parts_model(str(img_path), conf=conf_parts, verbose=False)[0]
        pred_parts = extract_yolo_predictions(res_parts, h, w, normalize_part_name)

        crop_preds_img: list[dict[str, Any]] = []
        pred_part_dmg_masks: list[dict[str, np.ndarray]] = []

        for pp in pred_parts:
            crop_pil, (tx1, ty1, tx2, ty2) = make_masked_part_crop(orig_bgr, pp["mask"], pad=10)
            ch, cw = ty2 - ty1, tx2 - tx1
            if ch <= 2 or cw <= 2:
                pred_part_dmg_masks.append({})
                continue
            res_crop = damage_model(crop_pil, conf=conf_dmg, verbose=False)[0]
            local_dmgs = extract_yolo_predictions(res_crop, ch, cw, normalize_damage_name)

            by_type: dict[str, np.ndarray] = {}
            for ld in local_dmgs:
                full_mask = np.zeros((h, w), dtype=np.uint8)
                full_mask[ty1:ty2, tx1:tx2] = ld["mask"]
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

        # ── 2. Match GT parts to Predicted parts -> compute delta_gt vs delta_pred ──
        part_level_entries: list[dict[str, Any]] = []
        pair_level_entries: list[dict[str, Any]] = []
        used_pred_parts: set[int] = set()

        for gp in gt_parts:
            gp_area = int((gp["mask"] > 0).sum())
            if gp_area == 0:
                continue

            gt_dmg_by_type: dict[str, np.ndarray] = {}
            gt_union = np.zeros((h, w), dtype=bool)
            for gd in gt_damages:
                inter_mask = np.logical_and(gd["mask"] > 0, gp["mask"] > 0)
                if int(inter_mask.sum()) == 0:
                    continue
                dt = gd["class_name"]
                if dt not in gt_dmg_by_type:
                    gt_dmg_by_type[dt] = np.zeros((h, w), dtype=bool)
                gt_dmg_by_type[dt] = np.logical_or(gt_dmg_by_type[dt], inter_mask)
                gt_union = np.logical_or(gt_union, inter_mask)

            if not gt_dmg_by_type:
                continue

            best_p_idx = -1
            best_p_iou = 0.0
            for p_idx, pp in enumerate(pred_parts):
                if p_idx in used_pred_parts or pp["class_name"] != gp["class_name"]:
                    continue
                iou_p = mask_iou(gp["mask"], pp["mask"])
                if iou_p > best_p_iou:
                    best_p_iou = iou_p
                    best_p_idx = p_idx

            matched_part = best_p_idx >= 0 and best_p_iou >= iou_match
            if matched_part:
                used_pred_parts.add(best_p_idx)
                pp_area = int((pred_parts[best_p_idx]["mask"] > 0).sum())
                pp_dmgs = pred_part_dmg_masks[best_p_idx]
            else:
                pp_area = 0
                pp_dmgs = {}

            # Part-level union entry (Table 7 definition: detected_part = matched_part & >=1 predicted damage)
            gt_dom_type = _select_dominant_damage_type(gp["class_name"], gt_dmg_by_type)
            delta_gt_part = min(100.0, (int(gt_union.sum()) / gp_area) * 100.0)
            if matched_part and pp_dmgs and pp_area > 0:
                pred_union = np.zeros((h, w), dtype=bool)
                for pm in pp_dmgs.values():
                    pred_union = np.logical_or(pred_union, pm > 0)
                pred_union = np.logical_and(pred_union, pred_parts[best_p_idx]["mask"] > 0)
                delta_pred_part = min(100.0, (int(pred_union.sum()) / pp_area) * 100.0)
                pred_dom_type: str | None = _select_dominant_damage_type(gp["class_name"], pp_dmgs)
                detected_part = True
            else:
                delta_pred_part = 0.0
                pred_dom_type = None
                detected_part = False

            part_level_entries.append({
                "image": img_path.name,
                "part": gp["class_name"],
                "damage_type": gt_dom_type,
                "gt_damage_type": gt_dom_type,
                "pred_damage_type": pred_dom_type,
                "part_iou": round(best_p_iou, 4) if matched_part else 0.0,
                "matched_part": matched_part,
                "detected_part": detected_part,
                "delta_gt": round(delta_gt_part, 2),
                "delta_pred": round(delta_pred_part, 2),
            })

            # Pair-level (part, damage_type) entry (preserved for backward compatibility)
            for dt, gt_inter_mask in gt_dmg_by_type.items():
                delta_gt = min(100.0, (int(gt_inter_mask.sum()) / gp_area) * 100.0)
                if matched_part and dt in pp_dmgs and pp_area > 0:
                    pred_inter = np.logical_and(pp_dmgs[dt] > 0, pred_parts[best_p_idx]["mask"] > 0)
                    delta_pred = min(100.0, (int(pred_inter.sum()) / pp_area) * 100.0)
                    both_detected = True
                else:
                    delta_pred = 0.0
                    both_detected = False

                pair_level_entries.append({
                    "image": img_path.name,
                    "part": gp["class_name"],
                    "damage_type": dt,
                    "part_iou": round(best_p_iou, 4) if matched_part else 0.0,
                    "matched_part": matched_part,
                    "both_detected": both_detected,
                    "delta_gt": round(delta_gt, 2),
                    "delta_pred": round(delta_pred, 2),
                })

        per_image_outputs.append({
            "image_name": img_path.name,
            "image_stem": img_path.stem,
            "gt_damages": gt_damages,
            "gt_all_damages_raw": gt_all_raw,
            "full_preds": full_preds,
            "crop_preds": crop_preds_img,
            "oracle_preds": oracle_preds_img,
            "part_level_entries": part_level_entries,
            "pair_level_entries": pair_level_entries,
        })

        if idx % 25 == 0 or idx == len(records):
            print(f"[EVAL] Processed {idx}/{len(records)} images...")

    # ── Aggregate All Paired Images ──
    all_summary = aggregate_evaluation_subset(per_image_outputs, iou_match=iou_match, include_samples=True)

    results: dict[str, Any] = {
        "num_images_evaluated": len(per_image_outputs),
        "iou_match_threshold": iou_match,
        "conf_parts": conf_parts,
        "conf_damage": conf_dmg,
        "split_json": str(split_json) if split_json else None,
        # Top-level mirrors of all_paired for 100% backward compatibility
        "domain_shift_full_vs_crop": all_summary["domain_shift_full_vs_crop"],
        "coverage_delta_accuracy": all_summary["coverage_delta_accuracy"],
        "agent_a_decision_agreement": all_summary["agent_a_decision_agreement"],
        "sample_part_entries": all_summary["sample_part_entries"],
        "sample_pairs": all_summary["sample_pairs"],
        "subsets": {
            "all_paired": all_summary,
        },
    }

    # ── Optional Strictly Held-Out Split Partitioning (--split-json) ──
    if split_json is not None:
        sets_lower, meta = _load_split_membership(split_json)
        stems_map = meta["stems"]

        train_imgs: list[dict[str, Any]] = []
        val_imgs: list[dict[str, Any]] = []
        test_imgs: list[dict[str, Any]] = []
        unmatched_imgs: list[dict[str, Any]] = []

        for item in per_image_outputs:
            nl = item["image_name"].lower()
            sl = item["image_stem"].lower()
            if nl in sets_lower["train"] or (nl not in sets_lower["val"] and nl not in sets_lower["test"] and sl in stems_map["train"]):
                train_imgs.append(item)
            elif nl in sets_lower["val"] or (nl not in sets_lower["test"] and sl in stems_map["val"]):
                val_imgs.append(item)
            elif nl in sets_lower["test"] or sl in stems_map["test"]:
                test_imgs.append(item)
            else:
                unmatched_imgs.append(item)

        held_out_imgs = val_imgs + test_imgs

        def _count_brief(items: list[dict[str, Any]]) -> dict[str, int]:
            n_parts = sum(len(x["part_level_entries"]) for x in items)
            n_det = sum(sum(1 for p in x["part_level_entries"] if p["detected_part"]) for x in items)
            n_3 = sum(sum(1 for g in x["gt_damages"] if g["class_name"] in SHARED_3_DAMAGES) for x in items)
            n_all = sum(len(x["gt_all_damages_raw"]) for x in items)
            return {
                "images": len(items),
                "gt_damaged_parts": n_parts,
                "detected_damaged_parts": n_det,
                "gt_3class_masks": n_3,
                "gt_all_class_masks": n_all,
            }

        results["split_audit"] = {
            "split_json_path": str(split_json),
            "split_seed": meta.get("seed"),
            "split_total_counts": meta.get("raw_counts"),
            "all_paired": _count_brief(per_image_outputs),
            "train_overlap": _count_brief(train_imgs),
            "held_out_val": _count_brief(val_imgs),
            "held_out_test": _count_brief(test_imgs),
            "held_out_val_test": _count_brief(held_out_imgs),
            "unmatched": _count_brief(unmatched_imgs),
        }

        print("\n[SPLIT AUDIT] Phase 1 Split Overlap on Paired HITL Evaluation Set:")
        for k in ("all_paired", "train_overlap", "held_out_val", "held_out_test", "held_out_val_test", "unmatched"):
            c = results["split_audit"][k]
            print(
                f"  - {k:18s}: {c['images']:3d} images | {c['gt_damaged_parts']:4d} GT damaged parts "
                f"({c['detected_damaged_parts']:4d} detected) | {c['gt_3class_masks']:4d} 3-class masks | "
                f"{c['gt_all_class_masks']:4d} all-class masks"
            )

        results["subsets"]["held_out_val_test"] = aggregate_evaluation_subset(
            held_out_imgs, iou_match=iou_match, include_samples=True
        )
        results["subsets"]["train_overlap"] = aggregate_evaluation_subset(
            train_imgs, iou_match=iou_match, include_samples=False
        )

    return results


def _print_subset_tables(title: str, sub: dict[str, Any]) -> None:
    print(f"\n{'=' * 78}")
    print(
        f"## {title} (images={sub['num_images']}, GT damaged parts={sub['num_gt_damaged_parts']}, "
        f"detected={sub['num_detected_damaged_parts']}, 3-class masks={sub['num_gt_3class_masks']}, "
        f"all-class masks={sub['num_gt_all_class_masks']})"
    )
    print(f"{'=' * 78}")

    ds = sub["domain_shift_full_vs_crop"]
    print("\n### Table A: Phase 2 (`best.pt`) Domain Shift — Full Image vs. Cropped Part Image\n")
    print("| Evaluation Regime | TP / FP / FN | Precision | Recall | F1 | Mean TP IoU |")
    print("|---|---:|---:|---:|---:|---:|")
    for regime_key, mode_key, label in [
        ("shared_3class", "full_image", "Full image (3 shared classes: dent, scratch, crack)"),
        ("shared_3class", "predicted_part_crops", "Cropped part (3 shared classes)"),
        ("shared_3class", "oracle_gt_part_crops", "Oracle GT crop (3 shared classes)"),
        ("class_agnostic_all", "full_image", "Full image (class-agnostic all damages)"),
        ("class_agnostic_all", "predicted_part_crops", "Cropped part (class-agnostic all damages)"),
        ("class_agnostic_all", "oracle_gt_part_crops", "Oracle GT crop (class-agnostic all damages)"),
    ]:
        m = ds[mode_key][regime_key]
        iou_s = f"{m['mean_tp_mask_iou']:.4f}" if m["mean_tp_mask_iou"] is not None else "N/A"
        print(
            f"| {label} | {m['tp']} / {m['fp']} / {m['fn']} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {iou_s} |"
        )

    print("\n### Table B: Coverage Ratio (δ_pred vs. δ_gt) Accuracy & Signed Error Distribution\n")
    print("| Subset | n | MAE (pp) | RMSE (pp) | Med AE | Signed Bias | Med Signed | Signed SD | Signed IQR | Pearson r | Spearman ρ |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sub_key, label in [
        ("all_gt_damaged_parts", "All GT damaged parts (missed=0%)"),
        ("detected_damaged_parts", "Detected damaged parts only"),
        ("matched_both_detected", "Pair-level: matched part & exact dmg"),
    ]:
        d = sub["coverage_delta_accuracy"][sub_key]
        if d.get("n", 0) == 0:
            print(f"| {label} | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |")
            continue
        pr_s = f"{d['pearson_r']:.4f}" if d.get("pearson_r") is not None else "N/A"
        sp_s = f"{d['spearman_rho']:.4f}" if d.get("spearman_rho") is not None else "N/A"
        print(
            f"| {label} | {d['n']} | {d['mae_pp']:.2f} | {d['rmse_pp']:.2f} | {d['median_ae_pp']:.2f} | "
            f"{d['signed_mean_bias_pp']:+.2f} | {d['median_signed_error_pp']:+.2f} | "
            f"{d['signed_error_sd_pp']:.2f} | {d['signed_error_iqr_pp']:.2f} | {pr_s} | {sp_s} |"
        )

    print("\n### Table C: Agent A (REPAIR / REPLACE) Agreement, 2x2 Matrix, Wilson 95% CI & Baselines\n")
    print("| Subset | Thr | n | TP / FP / FN / TN | Always-REPAIR Acc | Accuracy (95% Wilson CI) | REPLACE P/R/F1 | REPAIR P/R/F1 | κ |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for sub_key, label in [
        ("detected_damaged_parts", "Detected Parts"),
        ("all_gt_damaged_parts", "All GT Parts"),
    ]:
        by_thr = sub["agent_a_decision_agreement"][sub_key]["by_threshold"]
        for thr_lbl in ["30%", "40%", "50%"]:
            t = by_thr[thr_lbl]
            if t["n"] == 0:
                print(f"| {label} | {thr_lbl} | 0 | N/A | N/A | N/A | N/A | N/A | N/A |")
                continue
            cm = t["confusion_matrix"]
            ci = t["accuracy_wilson_95ci"]
            print(
                f"| {label} | {thr_lbl} | {t['n']} | "
                f"{cm['TP_replace']} / {cm['FP_replace']} / {cm['FN_replace']} / {cm['TN_repair']} | "
                f"{t['always_repair_accuracy'] * 100:.2f}% | "
                f"{t['accuracy'] * 100:.2f}% [{ci[0] * 100:.2f}%, {ci[1] * 100:.2f}%] | "
                f"{t['precision_replace']:.3f}/{t['recall_replace']:.3f}/{t['f1_replace']:.3f} | "
                f"{t['precision_repair']:.3f}/{t['recall_repair']:.3f}/{t['f1_repair']:.3f} | "
                f"{t['cohens_kappa']:.3f} |"
            )

    print("\n### Table D: Threshold Switching Sensitivity (All GT Damaged Parts vs. Detected Parts)\n")
    print("| Subset | Transition | GT Switches | Pred Switches |")
    print("|---|---|---:|---:|")
    for sub_key, label in [
        ("all_gt_damaged_parts", "All GT Damaged Parts"),
        ("detected_damaged_parts", "Detected Damaged Parts"),
    ]:
        sw = sub["agent_a_decision_agreement"][sub_key]["threshold_switches"]
        for trans, val in sw.items():
            print(
                f"| {label} | {trans} | {val['gt_switches']} ({val['gt_switch_percent']}%) | "
                f"{val['pred_switches']} ({val['pred_switch_percent']}%) |"
            )


def print_markdown_tables(results: dict[str, Any]) -> None:
    if "split_audit" in results:
        sa = results["split_audit"]
        print("\n### Phase 1 Split Leakage Audit on Paired HITL Dataset\n")
        print("| Partition | Images | GT Damaged Parts | Detected Parts | GT 3-Class Masks | GT All-Class Masks |")
        print("|---|---:|---:|---:|---:|---:|")
        for key, label in [
            ("all_paired", "All paired HITL images"),
            ("train_overlap", "Phase 1 Train overlap (excluded)"),
            ("held_out_val", "Phase 1 Held-out Val"),
            ("held_out_test", "Phase 1 Held-out Test"),
            ("held_out_val_test", "Strictly Held-out (Val + Test)"),
            ("unmatched", "Unmatched (not in split JSON)"),
        ]:
            c = sa[key]
            print(
                f"| {label} | {c['images']} | {c['gt_damaged_parts']} | "
                f"{c['detected_damaged_parts']} | {c['gt_3class_masks']} | {c['gt_all_class_masks']} |"
            )

    _print_subset_tables("All Paired HITL Images", results["subsets"]["all_paired"])
    if "held_out_val_test" in results["subsets"]:
        _print_subset_tables(
            "Strictly Phase 1 Held-Out Subset (Val + Test Only, Excluding All 798 Train Images)",
            results["subsets"]["held_out_val_test"],
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate dual-stage YOLO chain, coverage ratio delta, and Agent A threshold sensitivity."
    )
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Root directory of Humans in the Loop dataset (Supervisely, COCO, or YOLO-seg).")
    parser.add_argument("--parts-model", type=Path, default=PROJECT_ROOT / "parts_model.pt", help="Path to Phase 1 parts YOLO model.")
    parser.add_argument("--damage-model", type=Path, default=PROJECT_ROOT / "best.pt", help="Path to Phase 2 damage YOLO model.")
    parser.add_argument("--parts-coco", type=Path, default=None, help="Optional explicit COCO JSON path for parts.")
    parser.add_argument("--damages-coco", type=Path, default=None, help="Optional explicit COCO JSON path for damages.")
    parser.add_argument("--split", type=str, default=None, help="Optional split filter (e.g., test, valid, val).")
    parser.add_argument(
        "--split-json",
        type=Path,
        default=None,
        help="Optional Phase 1 locked split JSON (e.g., phase1_split_80_10_10.json) to evaluate BOTH all paired images AND strictly held-out (val + test) images.",
    )
    parser.add_argument("--conf-parts", type=float, default=0.25, help="Confidence threshold for parts_model.pt.")
    parser.add_argument("--conf-dmg", type=float, default=0.25, help="Confidence threshold for best.pt.")
    parser.add_argument("--iou-match", type=float, default=0.50, help="Mask IoU threshold for matching predictions to GT.")
    parser.add_argument("--max-images", type=int, default=None, help="Optional limit on number of images.")
    parser.add_argument(
        "--no-contextual-broken-part",
        action="store_true",
        help="Disable mapping HITL 'Broken part' on glass/lamp to shatter/broken_lamp.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (defaults to chain_delta_results_clean.json when --split-json is set, else chain_delta_results.json).",
    )
    args = parser.parse_args()

    output_path = args.output
    if output_path is None:
        default_name = "chain_delta_results_clean.json" if args.split_json else "chain_delta_results.json"
        output_path = REVISION_DIR / default_name

    if not args.dataset_dir.exists():
        print(f"ERROR: --dataset-dir not found: {args.dataset_dir}", file=sys.stderr)
        return 1
    if not args.parts_model.exists():
        print(f"ERROR: --parts-model not found: {args.parts_model}", file=sys.stderr)
        return 1
    if not args.damage_model.exists():
        print(f"ERROR: --damage-model not found: {args.damage_model}", file=sys.stderr)
        return 1
    if args.split_json is not None and not args.split_json.exists():
        print(f"ERROR: --split-json not found: {args.split_json}", file=sys.stderr)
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
        contextual_broken_part=not args.no_contextual_broken_part,
    )
    if not records:
        print(f"ERROR: No valid annotated images (parts/damages) found in {args.dataset_dir}", file=sys.stderr)
        return 1

    if args.max_images and args.max_images > 0:
        records = records[: args.max_images]

    print(f"[DATASET] Evaluating {len(records)} annotated images from {args.dataset_dir}")
    results = evaluate_dataset(
        records,
        parts_model,
        damage_model,
        conf_parts=args.conf_parts,
        conf_dmg=args.conf_dmg,
        iou_match=args.iou_match,
        split_json=args.split_json,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print_markdown_tables(results)
    print(f"\nSaved full JSON results -> {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
