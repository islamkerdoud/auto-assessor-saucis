# Dual-Stage Instance Segmentation and Hybrid Deterministic-LLM Cost Estimation with Human-in-the-Loop Validation for Automotive Insurance Damage Assessment — Reproducibility Package

This supplementary release contains the exact agent prompts, structured output schemas, deterministic classification rules, configuration tables, evaluation scripts, and archived experimental results supporting the paper.

> **Blinding & Security Notice**: All local machine paths, credentials, environment files (`.env`), and identifying metadata have been excluded or sanitized for double-blind peer review.

---

## Contents

| File | Description |
|---|---|
| `prompts_and_schemas.py` | System prompts and `TypedDict` structured output schemas for Agents B, B2, C, D, and Final QA (`gemini-3.1-pro-preview`, `temperature=0.2`). |
| `classifier.py` | Agent A deterministic rule tree (`REPLACE` / `REPAIR` / `MANUAL_REVIEW`, `REPLACE_COVERAGE_THRESHOLD = 40.0%`). |
| `customs.json` | Algerian customs import duty (`tax_customs_rate = 0.38`) and flat CIF freight/insurance fee (`cif_flat_fee_dzd = 3500`). |
| `parts_registry.json` | 21-component registry with trilingual (`en`/`fr`/`ar`) search names, size categories, structural flags, and local installation costs (DZD). |
| `test_cases.json` | 5 benchmark damage payloads (4 end-to-end vehicle scenarios + 1 fixed reproducibility case). |
| `run_repeated_financial_eval.py` | Runner executing `n=10` consecutive pipeline passes per case with full token, grounding URL, exchange-rate, and latency telemetry. |
| `financial_runs_archive.json` | Complete archive of all `50` consecutive live runs (`n=10 × 5` cases, executed `2026-12-08` to `2026-12-09`) including `265` grounding URL records and refreshed parallel exchange rates (`EUR_DZD=278.0`, `USD_DZD=252.0`, `GBP_DZD=314.0`, `CNY_DZD=36.0`, `CAD_DZD=177.5`, `AED_DZD=69.0`). |
| `analyze_30_cases_full.py` | 30-part expert benchmark audit, No-B2 vs. Full-Pipeline comparison, and Bland–Altman analysis. |
| `analyze_30_cases_full_summary.json` | Machine-readable 30-part benchmark statistics (`12/30` strict in-range, `15/30` within ±1%, `11.84%` mean bound APD, Bland–Altman bias & 95% LoA). |
| `bland_altman_30parts_full.png` | 300-DPI Bland–Altman plot (absolute DZD and relative % panels). |
| `eval_chain_and_delta.py` | Standalone dual-stage perception chain (`full` vs. `cropped` vs. `oracle`), coverage ratio $\delta$ signed/unsigned error, split-leakage audit (`--split-json`), and Agent A threshold sensitivity (`30%` / `40%` / `50%`) evaluator with 2×2 confusion matrix and 95% Wilson CIs. |
| `chain_delta_results_clean.json` | Leak-free chained perception evaluation summary produced by `eval_chain_and_delta.py` using the final released checkpoints audited against `phase1_split_80_10_10.json` (`426` paired images total: `333` Phase 1 train-overlap excluded, `93` strictly held-out val+test images unseen by both stages; `478` GT damaged parts, `362` detected). |
| `phase1_split_80_10_10.json` | Locked stratified 80/10/10 Phase 1 partition (`seed=42`, `798` train / `100` validation / `100` held-out test images across `998` images). |
| `phase1_clean_eval_summary_final.json` | Clean Phase 1 `YOLO26m-seg` (`overlap_mask=False`, `102` epochs, best epoch `67`) validation and held-out test metrics (`88.63%` test mask mAP@50, `66.41%` test mask mAP@50-95 across `1,619` test instances). |
| `weights/parts_model.pt` | Phase 1 clean trained `YOLO26m-seg` part segmentation weights (sanitized metadata, 21 vehicle body components, `overlap_mask=False`, `imgsz=800`, `102` epochs on locked 80/10/10 split). |
| `weights/best.pt` | Phase 2 trained `YOLO26-seg` damage segmentation weights (sanitized metadata, 6 CarDD damage classes, `ultralytics 8.4.58`, `imgsz=640`, `batch=3`, `MuSGD`, `100` epochs). |

---

## Model & System Hyperparameters

- **Vision Phase 1 (Part Segmentation)**: `YOLO26m-seg` (`21` vehicle body components, `imgsz=800`, `conf=0.25`, `overlap_mask=False`, `AdamW`, `lr0=0.0008`, `cos_lr=True`, `patience=35`, trained `102` epochs on locked 80/10/10 split `798/100/100`; held-out test mask mAP@50 = `88.63%`, test mask mAP@50-95 = `66.41%`).
- **Vision Phase 2 (Damage Segmentation)**: `YOLO26-seg` (`6` CarDD classes: `dent`, `scratch`, `crack`, `glass_shatter`, `lamp_broken`, `tire_flat`; `ultralytics 8.4.58`, `imgsz=640`, `batch=3`, `MuSGD`, `lr0=0.01`, `lrf=0.01`, `100` epochs, `patience=25`, `close_mosaic=10`, `cos_lr=True`, `seed=0`, `conf=0.25`, `10 px` masked crop padding).
- **LLM Reasoning Backbone**: `gemini-3.1-pro-preview` via Vertex AI (`google-genai` SDK), `temperature=0.2`, 2-pass search-then-format pattern (`google_search` tool in Pass 1; JSON schema enforcement in Pass 2).
- **Price Verification**: Agent B2 range estimation with `±25%` (`PRICE_TOLERANCE=0.25`) acceptance tolerance and up to `MAX_PRICE_RETRIES=3` re-search rounds.
- **Currency & Customs Formula**: `P_DZD = round(P_foreign * R_parallel * (1 + 0.38) + 3500)`.

---

## Exact Reproduction Steps

### 1. Re-analyze Archived 30-Part Benchmark & Bland–Altman Plot
```bash
python analyze_30_cases_full.py
```

### 2. Run Repeated Financial Evaluation (`n=10` per case)
Set your Vertex AI credentials in `.env` (`VITE_GCP_PROJECT_ID`, `VITE_GCP_LOCATION`, `GOOGLE_APPLICATION_CREDENTIALS`) from the repository root, then run:
```bash
python revision_eval/run_repeated_financial_eval.py --cases revision_eval/test_cases.json --runs 10 --sleep 5 --resume
```

### 3. Run Leak-Free Dual-Stage Perception & Coverage $\delta$ Evaluation (Local or Colab)
Download the Humans in the Loop Car Parts & Damages dataset (Supervisely, COCO, or YOLO-seg format), then run:
```bash
python eval_chain_and_delta.py \
  --dataset-dir /path/to/car-parts-and-car-damages \
  --parts-model weights/parts_model.pt \
  --damage-model weights/best.pt \
  --split-json phase1_split_80_10_10.json \
  --output chain_delta_results_clean.json
```
