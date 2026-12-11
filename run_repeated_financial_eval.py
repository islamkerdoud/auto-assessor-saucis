"""
Repeated Financial Evaluation Runner (n=10 per test case)
=========================================================
Runs end-to-end vehicle damage payloads through the real Hybrid Financial Orchestrator
(without modifying any production app files) and archives full telemetry,
per-part decisions/costs, Agent D isolated costs, retrieved grounding URLs,
raw foreign prices/currencies, parallel exchange rates, wall-clock runtimes,
and Gemini token usage / estimated USD cost.

Usage:
  1. Copy revision_eval/test_cases_template.json -> revision_eval/test_cases.json
     and fill in your exact saved YOLO payloads + expert reference totals.
     (Optionally include "images": {"front": "...", ...} and pass --build-from-images
      to generate YOLO damage payloads once via the local YOLO models.)
  2. Run:
       python revision_eval/run_repeated_financial_eval.py
     Optional flags:
       --cases revision_eval/test_cases.json
       --output revision_eval/financial_runs_archive.json
       --runs 10
       --sleep 5
       --resume
       --build-from-images
       --case peugeot_307
       --input-price-per-1m 2.00
       --output-price-per-1m 12.00
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Ensure UTF-8 console output on Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REVISION_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
load_dotenv(PROJECT_ROOT / ".env")

# Handle doubled quotes in .env (e.g. GOOGLE_APPLICATION_CREDENTIALS=""C:\path.json"")
if not os.getenv("GOOGLE_APPLICATION_CREDENTIALS") and (PROJECT_ROOT / ".env").exists():
    for _line in (PROJECT_ROOT / ".env").read_text(encoding="utf-8").splitlines():
        _s = _line.strip()
        if _s.startswith("GOOGLE_APPLICATION_CREDENTIALS="):
            _val = _s.split("=", 1)[1].strip().strip('"').strip("'")
            if _val:
                os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = _val
            break

from api.agents.orchestrator import Orchestrator  # noqa: E402


DEFAULT_CASES_PATH = REVISION_DIR / "test_cases.json"
TEMPLATE_CASES_PATH = REVISION_DIR / "test_cases_template.json"
DEFAULT_ARCHIVE_PATH = REVISION_DIR / "financial_runs_archive.json"

# Default Vertex AI Gemini 3.1 Pro Preview reference rates (USD per 1M tokens, <=200k context).
# Override via --input-price-per-1m / --output-price-per-1m if billing tier differs.
DEFAULT_INPUT_USD_PER_1M = 2.00
DEFAULT_OUTPUT_USD_PER_1M = 12.00


class _ModelsTelemetryProxy:
    """Transparent proxy around client.models to capture token usage and grounding URLs."""

    def __init__(self, real_models: Any, telemetry_log: list[dict[str, Any]]):
        self._real_models = real_models
        self._telemetry_log = telemetry_log

    def generate_content(self, *args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        response = self._real_models.generate_content(*args, **kwargs)
        latency_s = round(time.perf_counter() - t0, 3)

        config = kwargs.get("config")
        use_search = bool(getattr(config, "tools", None))
        has_schema = bool(getattr(config, "response_schema", None))
        model_name = kwargs.get("model", "unknown")

        usage = getattr(response, "usage_metadata", None)
        prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        candidates_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
        thoughts_tokens = int(getattr(usage, "thoughts_token_count", 0) or 0)
        cached_tokens = int(getattr(usage, "cached_content_token_count", 0) or 0)
        total_tokens = int(getattr(usage, "total_token_count", 0) or 0)

        grounding_urls: list[dict[str, str]] = []
        search_queries: list[str] = []
        candidates = getattr(response, "candidates", None) or []
        for cand in candidates:
            gm = getattr(cand, "grounding_metadata", None)
            if not gm:
                continue
            queries = getattr(gm, "web_search_queries", None) or []
            search_queries.extend([str(q) for q in queries])
            chunks = getattr(gm, "grounding_chunks", None) or []
            for ch in chunks:
                web = getattr(ch, "web", None)
                if web and getattr(web, "uri", None):
                    grounding_urls.append({
                        "uri": str(web.uri),
                        "title": str(getattr(web, "title", "") or ""),
                    })

        self._telemetry_log.append({
            "call_idx": len(self._telemetry_log) + 1,
            "model": model_name,
            "use_search": use_search,
            "has_schema": has_schema,
            "latency_s": latency_s,
            "prompt_tokens": prompt_tokens,
            "candidates_tokens": candidates_tokens,
            "thoughts_tokens": thoughts_tokens,
            "cached_tokens": cached_tokens,
            "total_tokens": total_tokens,
            "search_queries": search_queries,
            "grounding_urls": grounding_urls,
        })
        return response

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real_models, name)


class _ClientTelemetryProxy:
    """Transparent proxy around genai.Client exposing a telemetry-enabled .models."""

    def __init__(self, real_client: Any, telemetry_log: list[dict[str, Any]]):
        self._real_client = real_client
        self.models = _ModelsTelemetryProxy(real_client.models, telemetry_log)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real_client, name)


class InstrumentedOrchestrator(Orchestrator):
    """
    Subclass of production Orchestrator that captures intermediate outputs
    (Agent B/C/B2 procurement, exchange rates, Agent D repair_plan, and
    Gemini API token/grounding metadata) without altering api/agents/orchestrator.py.
    """

    def __init__(self) -> None:
        super().__init__()
        self.call_telemetry: list[dict[str, Any]] = []
        self.captured_procurement: list[dict[str, Any]] = []
        self.captured_rate_info: dict[str, Any] = {}
        self.captured_price_ranges: dict[str, Any] = {}
        self.captured_repair_estimates: list[dict[str, Any]] = []
        self.captured_final_report: dict[str, Any] = {}
        # Wrap client in-place on this instance only (Client.models is read-only property)
        self.client = _ClientTelemetryProxy(self.client, self.call_telemetry)

    def reset_capture(self) -> None:
        self.call_telemetry.clear()
        self.captured_procurement = []
        self.captured_rate_info = {}
        self.captured_price_ranges = {}
        self.captured_repair_estimates = []
        self.captured_final_report = {}

    def _run_verified_procurement(self, unique_replace_list, car_model, car_year, update_status):
        procurement_enriched, rate_info, price_ranges = super()._run_verified_procurement(
            unique_replace_list, car_model, car_year, update_status
        )
        self.captured_procurement = procurement_enriched
        self.captured_rate_info = rate_info
        self.captured_price_ranges = price_ranges
        return procurement_enriched, rate_info, price_ranges

    def _run_agent_d(self, repair_parts, car_model, car_year, update_status):
        repair_plan = super()._run_agent_d(repair_parts, car_model, car_year, update_status)
        self.captured_repair_estimates = repair_plan
        return repair_plan

    def _run_final_agent(
        self,
        replace_parts,
        repair_parts,
        review_parts,
        procurement_enriched,
        repair_estimates,
        rate_info,
        car_model,
        car_year,
        update_status,
    ):
        report = super()._run_final_agent(
            replace_parts,
            repair_parts,
            review_parts,
            procurement_enriched,
            repair_estimates,
            rate_info,
            car_model,
            car_year,
            update_status,
        )
        self.captured_final_report = report
        return report


def build_yolo_payload_from_images(case: dict[str, Any]) -> dict[str, Any]:
    """Optional helper to run local YOLO parts + damage models when raw image paths are provided."""
    from api.services.yolo_service import run_parts_detection_multi, run_damage_detection_for_parts

    images = case.get("images") or {}
    if not images:
        raise ValueError(f"Case '{case.get('case_id')}' has neither 'angles' damages nor 'images'.")

    resolved_paths: dict[str, str] = {}
    for angle, raw_path in images.items():
        if not raw_path:
            continue
        p = Path(raw_path)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        if not p.exists():
            raise FileNotFoundError(f"Image not found for {case.get('case_id')} ({angle}): {p}")
        resolved_paths[angle] = str(p)

    parts_by_angle = run_parts_detection_multi(resolved_paths)
    selected_parts = []
    for angle, adata in parts_by_angle.items():
        for part in adata.get("parts", []):
            selected_parts.append({
                "class_name": part["class_name"],
                "pixel_area": part["pixel_area"],
                "crop_b64": part["crop_b64"],
                "angle": angle,
            })

    dmg_result = run_damage_detection_for_parts(
        resolved_paths, case["car"], str(case["year"]), selected_parts
    )
    angles_payload: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for d in dmg_result.get("damages", []):
        ang = d["angle"]
        angles_payload.setdefault(ang, {"damages": []})
        angles_payload[ang]["damages"].append({
            "part": d["part"],
            "type": d["type"],
            "damage_coverage_percent": d["damage_coverage_percent"],
        })
    return angles_payload


def count_damages(angles_dict: dict[str, Any]) -> int:
    return sum(len(v.get("damages", [])) for v in (angles_dict or {}).values())


def load_and_validate_cases(cases_path: Path, build_from_images: bool) -> list[dict[str, Any]]:
    if not cases_path.exists():
        raise FileNotFoundError(
            f"Cases file not found: {cases_path}\n"
            f"Copy {TEMPLATE_CASES_PATH} to {DEFAULT_CASES_PATH} and populate your exact saved YOLO payloads."
        )

    with open(cases_path, "r", encoding="utf-8") as f:
        cases = json.load(f)

    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{cases_path} must be a non-empty JSON list of test cases.")

    updated_from_yolo = False
    for idx, case in enumerate(cases, 1):
        if "case_id" not in case:
            case["case_id"] = f"{case.get('car', 'car').lower().replace(' ', '_')}_{idx}"
        if "car" not in case or "year" not in case:
            raise ValueError(f"Case #{idx} missing 'car' or 'year'.")

        if count_damages(case.get("angles", {})) == 0:
            if build_from_images and case.get("images"):
                print(f"[YOLO] Extracting payload from images for {case['car']} ({case['year']})...")
                case["angles"] = build_yolo_payload_from_images(case)
                updated_from_yolo = True
            else:
                raise ValueError(
                    f"Case '{case['case_id']}' ({case['car']} {case['year']}) has 0 damages in 'angles'.\n"
                    f"Populate 'angles.<angle>.damages' in {cases_path} with your saved YOLO payload "
                    f"(or supply 'images' and pass --build-from-images)."
                )

    if updated_from_yolo:
        with open(cases_path, "w", encoding="utf-8") as f:
            json.dump(cases, f, indent=2, ensure_ascii=False)
        print(f"[YOLO] Saved extracted payloads back to {cases_path}")

    return cases


def compute_usd_cost(
    prompt_tokens: int,
    candidates_tokens: int,
    thoughts_tokens: int,
    input_price_per_1m: float,
    output_price_per_1m: float,
) -> float:
    billable_output = candidates_tokens + thoughts_tokens
    usd = (prompt_tokens / 1_000_000.0) * input_price_per_1m + (
        billable_output / 1_000_000.0
    ) * output_price_per_1m
    return round(usd, 6)


def extract_per_part_records(
    final_report: dict[str, Any],
    procurement_enriched: list[dict[str, Any]],
    repair_estimates: list[dict[str, Any]],
    expert_parts: dict[str, Any],
) -> list[dict[str, Any]]:
    from api.agents.classifier import get_part_info

    proc_lookup = {p["part"]: p for p in procurement_enriched}
    repair_lookup = {r["part"]: r for r in repair_estimates}

    records: list[dict[str, Any]] = []
    for item in final_report.get("final_report", []):
        part = item.get("part", "")
        angle = item.get("angle", "")
        decision = item.get("decision", "")
        ai_cost = int(item.get("cost_dzd", 0) or 0)

        rec: dict[str, Any] = {
            "part": part,
            "angle": angle,
            "decision": decision,
            "ai_cost_dzd": ai_cost,
            "warnings": item.get("warnings", ""),
            "market_comparison": item.get("market_comparison", ""),
        }

        if decision.lower() == "replace":
            proc = proc_lookup.get(part, {})
            rec["recommended_part_dzd"] = proc.get("recommended_dzd")
            rec["install_cost_dzd"] = get_part_info(part)["install_cost_dzd"]
            rec["recommendation_basis"] = proc.get("recommendation_basis")
        elif decision.lower() == "repair":
            rep = repair_lookup.get(part, {})
            rec["agent_d_labor_dzd"] = rep.get("labor_cost_dzd")
            rec["agent_d_paint_dzd"] = rep.get("paint_cost_dzd")
            rec["agent_d_total_dzd"] = rep.get("total_repair_dzd")
            rec["agent_d_reasoning"] = rep.get("reasoning", "")

        # Optional per-part expert ground truth lookup:
        # Supports either "part@angle" key or "part" key in expert_parts
        exp_val = None
        if isinstance(expert_parts, dict):
            exp_val = expert_parts.get(f"{part}@{angle}", expert_parts.get(part))
        if isinstance(exp_val, (int, float)) and exp_val > 0:
            rec["expert_cost_dzd"] = float(exp_val)
            rec["abs_error_dzd"] = round(ai_cost - float(exp_val), 2)
            rec["ape_percent"] = round(abs(ai_cost - float(exp_val)) / float(exp_val) * 100.0, 2)

        records.append(rec)
    return records


def run_single_iteration(
    orchestrator: InstrumentedOrchestrator,
    case: dict[str, Any],
    run_idx: int,
    input_usd_per_1m: float,
    output_usd_per_1m: float,
) -> dict[str, Any]:
    orchestrator.reset_capture()

    yolo_payload = {
        "car": case["car"],
        "year": str(case["year"]),
        "angles": case["angles"],
    }

    ts_utc = datetime.now(timezone.utc).isoformat()
    date_local = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    t0 = time.perf_counter()

    def quiet_cb(_msg: str) -> None:
        pass

    rates_file = PROJECT_ROOT / "api" / "config" / "exchange_rates.json"
    before_updated = None
    if rates_file.exists():
        try:
            before_updated = json.loads(rates_file.read_text(encoding="utf-8")).get("last_updated")
        except Exception:
            before_updated = None

    final_report = orchestrator.run_pipeline(yolo_payload, ui_callback=quiet_cb)
    runtime_s = round(time.perf_counter() - t0, 3)

    rates_file_data: dict[str, Any] = {}
    if rates_file.exists():
        try:
            rates_file_data = json.loads(rates_file.read_text(encoding="utf-8"))
        except Exception:
            rates_file_data = {}
    after_updated = rates_file_data.get("last_updated")
    rate_info_logged = {
        **orchestrator.captured_rate_info,
        "source_url": rates_file_data.get("source_url", ""),
        "cache_last_updated": after_updated,
        "refreshed_during_run": bool(after_updated and after_updated != before_updated),
    }

    grand_total = int(final_report.get("total_estimated_cost_dzd", 0) or 0)
    expert_total = case.get("expert_total_dzd")
    ape_percent = None
    if isinstance(expert_total, (int, float)) and expert_total > 0:
        ape_percent = round(abs(grand_total - float(expert_total)) / float(expert_total) * 100.0, 2)

    # Deduplicate retrieved grounding URLs across all search calls in this run
    seen_urls: set[str] = set()
    retrieved_urls: list[dict[str, str]] = []
    prompt_tokens = 0
    candidates_tokens = 0
    thoughts_tokens = 0
    total_tokens = 0
    per_call_breakdown: list[dict[str, Any]] = []

    for call in orchestrator.call_telemetry:
        prompt_tokens += call["prompt_tokens"]
        candidates_tokens += call["candidates_tokens"]
        thoughts_tokens += call["thoughts_tokens"]
        total_tokens += call["total_tokens"]

        for u in call["grounding_urls"]:
            if u["uri"] not in seen_urls:
                seen_urls.add(u["uri"])
                retrieved_urls.append(u)

        per_call_breakdown.append({
            "call_idx": call["call_idx"],
            "model": call["model"],
            "use_search": call["use_search"],
            "has_schema": call["has_schema"],
            "latency_s": call["latency_s"],
            "prompt_tokens": call["prompt_tokens"],
            "candidates_tokens": call["candidates_tokens"],
            "thoughts_tokens": call["thoughts_tokens"],
            "total_tokens": call["total_tokens"],
            "search_queries": call["search_queries"],
            "grounding_urls_count": len(call["grounding_urls"]),
        })

    estimated_usd = compute_usd_cost(
        prompt_tokens,
        candidates_tokens,
        thoughts_tokens,
        input_usd_per_1m,
        output_usd_per_1m,
    )

    agent_d_items = orchestrator.captured_repair_estimates or []
    agent_d_isolated_total = sum(int(r.get("total_repair_dzd", 0) or 0) for r in agent_d_items)

    per_part = extract_per_part_records(
        final_report,
        orchestrator.captured_procurement,
        agent_d_items,
        case.get("expert_parts", {}),
    )

    procurement_details = []
    for p in orchestrator.captured_procurement:
        part_name = p.get("part", "")
        procurement_details.append({
            "part": part_name,
            "recommended_dzd": p.get("recommended_dzd"),
            "recommendation_basis": p.get("recommendation_basis"),
            "b2_expected_range": orchestrator.captured_price_ranges.get(part_name),
            "prices": p.get("prices", []),
        })

    return {
        "case_id": case["case_id"],
        "vehicle": f"{case['car']} ({case['year']})",
        "run_number": run_idx,
        "timestamp_utc": ts_utc,
        "date_local": date_local,
        "status": "success",
        "wall_clock_runtime_s": runtime_s,
        "grand_total_dzd": grand_total,
        "expert_total_dzd": expert_total,
        "ape_percent": ape_percent,
        "per_part_results": per_part,
        "agent_d_isolated": {
            "total_dzd": agent_d_isolated_total,
            "items": agent_d_items,
        },
        "procurement_details": procurement_details,
        "retrieved_urls": retrieved_urls,
        "exchange_rate_used": rate_info_logged,
        "gemini_api_usage": {
            "num_api_calls": len(per_call_breakdown),
            "prompt_tokens": prompt_tokens,
            "candidates_tokens": candidates_tokens,
            "thoughts_tokens": thoughts_tokens,
            "total_tokens": total_tokens,
            "assumed_input_usd_per_1m": input_usd_per_1m,
            "assumed_output_usd_per_1m": output_usd_per_1m,
            "estimated_usd_cost": estimated_usd,
            "per_call_breakdown": per_call_breakdown,
        },
    }


def t_critical_95(df: int) -> float:
    """Two-sided 95% Student-t critical value; uses scipy if available."""
    if df <= 0:
        return float("nan")
    try:
        from scipy import stats

        return float(stats.t.ppf(0.975, df=df))
    except Exception:
        # Fallback lookup for small df
        table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 9: 2.262, 10: 2.228, 39: 2.023}
        return table.get(df, 1.96)


def compute_summary_statistics(
    cases: list[dict[str, Any]],
    runs: list[dict[str, Any]],
) -> dict[str, Any]:
    per_case_summary: dict[str, Any] = {}
    case_mean_apes: list[float] = []
    all_run_apes: list[float] = []
    case_cvs: list[float] = []

    for case in cases:
        cid = case["case_id"]
        c_runs = [r for r in runs if r.get("case_id") == cid and r.get("status") == "success"]
        totals = [r["grand_total_dzd"] for r in c_runs]
        runtimes = [r["wall_clock_runtime_s"] for r in c_runs]
        tokens = [r["gemini_api_usage"]["total_tokens"] for r in c_runs]
        usd_costs = [r["gemini_api_usage"]["estimated_usd_cost"] for r in c_runs]

        n = len(totals)
        mean_val = statistics.mean(totals) if n else 0.0
        sd_val = statistics.stdev(totals) if n > 1 else 0.0
        cv_val = (sd_val / mean_val * 100.0) if mean_val > 0 else 0.0
        if n > 1 and mean_val > 0:
            case_cvs.append(cv_val)

        exp_total = case.get("expert_total_dzd")
        ape_of_mean = None
        mean_run_ape = None
        if isinstance(exp_total, (int, float)) and exp_total > 0 and n:
            ape_of_mean = round(abs(mean_val - float(exp_total)) / float(exp_total) * 100.0, 2)
            run_apes = [r["ape_percent"] for r in c_runs if r.get("ape_percent") is not None]
            if run_apes:
                mean_run_ape = round(statistics.mean(run_apes), 2)
                case_mean_apes.append(mean_run_ape)
                all_run_apes.extend(run_apes)

        # Aggregate per-part stats across runs
        part_buckets: dict[str, dict[str, Any]] = {}
        for r in c_runs:
            for pr in r.get("per_part_results", []):
                key = f"{pr['part']}@{pr['angle']}"
                b = part_buckets.setdefault(key, {
                    "part": pr["part"],
                    "angle": pr["angle"],
                    "decisions": {},
                    "costs": [],
                    "part_only_costs": [],
                    "labor_costs": [],
                    "paint_costs": [],
                    "expert_cost_dzd": pr.get("expert_cost_dzd"),
                })
                dec = pr["decision"]
                b["decisions"][dec] = b["decisions"].get(dec, 0) + 1
                b["costs"].append(pr["ai_cost_dzd"])
                if pr.get("recommended_part_dzd") is not None:
                    b["part_only_costs"].append(pr["recommended_part_dzd"])
                if pr.get("agent_d_labor_dzd") is not None:
                    b["labor_costs"].append(pr["agent_d_labor_dzd"])
                if pr.get("agent_d_paint_dzd") is not None:
                    b["paint_costs"].append(pr["agent_d_paint_dzd"])

        def _ms_cv(vals: list[float]) -> dict[str, float] | None:
            if not vals:
                return None
            m_v = statistics.mean(vals)
            s_v = statistics.stdev(vals) if len(vals) > 1 else 0.0
            c_v = (s_v / m_v * 100.0) if m_v > 0 else 0.0
            return {"mean": round(m_v, 2), "sd": round(s_v, 2), "cv_percent": round(c_v, 2)}

        part_stats = []
        for key, b in part_buckets.items():
            c_list = b["costs"]
            pm = statistics.mean(c_list) if c_list else 0.0
            ps = statistics.stdev(c_list) if len(c_list) > 1 else 0.0
            pcv = (ps / pm * 100.0) if pm > 0 else 0.0
            exp_p = b.get("expert_cost_dzd")
            err_dzd = round(pm - exp_p, 2) if isinstance(exp_p, (int, float)) else None
            ape_p = round(abs(pm - exp_p) / exp_p * 100.0, 2) if isinstance(exp_p, (int, float)) and exp_p > 0 else None
            part_stats.append({
                "key": key,
                "part": b["part"],
                "angle": b["angle"],
                "decisions": b["decisions"],
                "mean_dzd": round(pm, 2),
                "sd_dzd": round(ps, 2),
                "cv_percent": round(pcv, 2),
                "agent_bc_part_only": _ms_cv(b["part_only_costs"]),
                "agent_d_labor": _ms_cv(b["labor_costs"]),
                "agent_d_paint": _ms_cv(b["paint_costs"]),
                "expert_cost_dzd": exp_p,
                "mean_error_dzd": err_dzd,
                "ape_percent": ape_p,
            })

        ci_95 = None
        if n > 1:
            hw = t_critical_95(n - 1) * (sd_val / math.sqrt(n))
            if not math.isnan(hw):
                ci_95 = [round(mean_val - hw, 2), round(mean_val + hw, 2)]

        per_case_summary[cid] = {
            "vehicle": f"{case['car']} ({case['year']})",
            "n_success": n,
            "mean_dzd": round(mean_val, 2),
            "sd_dzd": round(sd_val, 2),
            "cv_percent": round(cv_val, 2),
            "ci_95_dzd": ci_95,
            "min_dzd": min(totals) if totals else 0,
            "max_dzd": max(totals) if totals else 0,
            "expert_total_dzd": exp_total,
            "ape_of_mean_percent": ape_of_mean,
            "mean_run_ape_percent": mean_run_ape,
            "mean_runtime_s": round(statistics.mean(runtimes), 2) if runtimes else 0.0,
            "total_tokens": sum(tokens),
            "avg_estimated_usd": round(statistics.mean(usd_costs), 5) if usd_costs else 0.0,
            "total_estimated_usd": round(sum(usd_costs), 4),
            "per_part_stats": part_stats,
        }

    # Overall MAPE and 95% CI
    overall: dict[str, Any] = {
        "mean_cv_percent": round(statistics.mean(case_cvs), 2) if case_cvs else None,
        "total_tokens_all_runs": sum(r.get("gemini_api_usage", {}).get("total_tokens", 0) for r in runs if r.get("status") == "success"),
        "total_estimated_usd_all_runs": round(
            sum(r.get("gemini_api_usage", {}).get("estimated_usd_cost", 0.0) for r in runs if r.get("status") == "success"),
            4,
        ),
    }

    if case_mean_apes:
        k = len(case_mean_apes)
        mape_case = statistics.mean(case_mean_apes)
        sd_case = statistics.stdev(case_mean_apes) if k > 1 else 0.0
        half_width = t_critical_95(k - 1) * (sd_case / math.sqrt(k)) if k > 1 else float("nan")
        overall["case_level_mape_percent"] = round(mape_case, 2)
        overall["case_level_mape_95ci"] = (
            [round(mape_case - half_width, 2), round(mape_case + half_width, 2)]
            if k > 1 and not math.isnan(half_width)
            else None
        )

    if all_run_apes:
        m = len(all_run_apes)
        mape_runs = statistics.mean(all_run_apes)
        sd_runs = statistics.stdev(all_run_apes) if m > 1 else 0.0
        half_w_runs = t_critical_95(m - 1) * (sd_runs / math.sqrt(m)) if m > 1 else float("nan")
        overall["run_level_mape_percent"] = round(mape_runs, 2)
        overall["run_level_mape_95ci"] = (
            [round(mape_runs - half_w_runs, 2), round(mape_runs + half_w_runs, 2)]
            if m > 1 and not math.isnan(half_w_runs)
            else None
        )

    return {"per_case": per_case_summary, "overall": overall}


def print_summary(summary: dict[str, Any]) -> None:
    print("\n" + "=" * 134)
    print("FINANCIAL EVALUATION SUMMARY (n=10 repeated runs per case)")
    print("=" * 134)
    hdr = "{:<22} | {:>2} | {:>10} | {:>8} | {:>6} | {:>19} | {:>17} | {:>9} | {:>7} | {:>6} | {:>8}"
    print(hdr.format(
        "Vehicle", "n", "Mean(DZD)", "SD(DZD)", "CV(%)",
        "95% CI (DZD)", "Min-Max (DZD)", "Expert", "APE(%)", "Time", "Avg($)"
    ))
    print("-" * 134)

    for cid, s in summary["per_case"].items():
        exp_str = f"{int(s['expert_total_dzd']):,}" if s["expert_total_dzd"] else "N/A"
        ape_str = f"{s['mean_run_ape_percent']:.2f}" if s["mean_run_ape_percent"] is not None else "N/A"
        ci = s.get("ci_95_dzd")
        ci_str = f"[{int(round(ci[0])):,}, {int(round(ci[1])):,}]" if ci else "N/A"
        mm_str = f"{s['min_dzd']:,}-{s['max_dzd']:,}"
        print(hdr.format(
            s["vehicle"][:22],
            s["n_success"],
            f"{int(round(s['mean_dzd'])):,}",
            f"{int(round(s['sd_dzd'])):,}",
            f"{s['cv_percent']:.2f}",
            ci_str,
            mm_str,
            exp_str,
            ape_str,
            f"{s['mean_runtime_s']:.1f}s",
            f"${s.get('avg_estimated_usd', 0.0):.4f}",
        ))
        for ps in s.get("per_part_stats", []):
            dec_str = ", ".join(f"{k}:{v}" for k, v in ps["decisions"].items())
            err_str = f"err={ps['mean_error_dzd']:+,.0f} ({ps['ape_percent']:.1f}%)" if ps["ape_percent"] is not None else ""
            sub_bits = []
            if ps.get("agent_bc_part_only"):
                bc = ps["agent_bc_part_only"]
                sub_bits.append(f"B+C part={bc['mean']:,.0f}±{bc['sd']:,.0f} ({bc['cv_percent']:.1f}%)")
            if ps.get("agent_d_labor"):
                lb = ps["agent_d_labor"]
                sub_bits.append(f"D-labor={lb['mean']:,.0f}±{lb['sd']:,.0f} ({lb['cv_percent']:.1f}%)")
            if ps.get("agent_d_paint"):
                pt = ps["agent_d_paint"]
                sub_bits.append(f"D-paint={pt['mean']:,.0f}±{pt['sd']:,.0f} ({pt['cv_percent']:.1f}%)")
            extra = " | " + ", ".join(sub_bits) if sub_bits else ""
            print(
                f"    -> {ps['part']} [{ps['angle']}] ({dec_str}): "
                f"total={ps['mean_dzd']:,.0f}±{ps['sd_dzd']:,.0f} (CV={ps['cv_percent']:.1f}%){extra} {err_str}"
            )

    ov = summary["overall"]
    print("-" * 134)
    print(f"Mean CV across cases : {ov.get('mean_cv_percent')}%")
    if "case_level_mape_percent" in ov:
        print(f"Overall Case MAPE    : {ov['case_level_mape_percent']}% (95% CI: {ov.get('case_level_mape_95ci')})")
    if "run_level_mape_percent" in ov:
        print(f"Overall Run MAPE     : {ov['run_level_mape_percent']}% (95% CI: {ov.get('run_level_mape_95ci')})")
    print(f"Total Tokens         : {ov.get('total_tokens_all_runs', 0):,}")
    print(f"Estimated API Cost   : ${ov.get('total_estimated_usd_all_runs', 0.0):.4f} USD")
    print("=" * 134)


def save_archive(archive_path: Path, archive_data: dict[str, Any]) -> None:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with open(archive_path, "w", encoding="utf-8") as f:
        json.dump(archive_data, f, indent=2, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run n=10 repeated financial evaluation through Hybrid Financial Orchestrator.")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES_PATH, help="Path to test cases JSON.")
    parser.add_argument("--output", type=Path, default=DEFAULT_ARCHIVE_PATH, help="Archive JSON output path.")
    parser.add_argument("--runs", type=int, default=10, help="Consecutive runs per case (default: 10).")
    parser.add_argument("--sleep", type=float, default=5.0, help="Seconds to sleep between runs (default: 5.0).")
    parser.add_argument("--max-retries", type=int, default=3, help="Retries on transient run failure (default: 3).")
    parser.add_argument("--resume", action="store_true", help="Resume from existing archive JSON without repeating completed runs.")
    parser.add_argument("--build-from-images", action="store_true", help="Run local YOLO models once if a case supplies 'images' instead of 'angles'.")
    parser.add_argument("--case", type=str, default=None, help="Filter to a single case_id.")
    parser.add_argument("--input-price-per-1m", type=float, default=DEFAULT_INPUT_USD_PER_1M, help="USD per 1M input tokens.")
    parser.add_argument("--output-price-per-1m", type=float, default=DEFAULT_OUTPUT_USD_PER_1M, help="USD per 1M output/thinking tokens.")
    args = parser.parse_args()

    cases = load_and_validate_cases(args.cases, build_from_images=args.build_from_images)
    if args.case:
        cases = [c for c in cases if c["case_id"] == args.case]
        if not cases:
            raise ValueError(f"No case matched --case={args.case}")

    archive: dict[str, Any] = {
        "metadata": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "runs_per_case": args.runs,
            "cases_file": str(args.cases),
        },
        "runs": [],
        "summary": {},
    }
    completed_keys: set[tuple[str, int]] = set()

    if args.resume and args.output.exists():
        with open(args.output, "r", encoding="utf-8") as f:
            archive = json.load(f)
        for r in archive.get("runs", []):
            if r.get("status") == "success":
                completed_keys.add((r["case_id"], int(r["run_number"])))
        print(f"[RESUME] Loaded {len(completed_keys)} completed run(s) from {args.output}")

    orchestrator = InstrumentedOrchestrator()

    for case in cases:
        cid = case["case_id"]
        print(f"\n=== Evaluating {case['car']} ({case['year']}) [case_id={cid}] ===")
        for run_idx in range(1, args.runs + 1):
            if (cid, run_idx) in completed_keys:
                print(f"  [SKIP] {cid} run {run_idx}/{args.runs} already completed.")
                continue

            record: dict[str, Any] | None = None
            for attempt in range(1, args.max_retries + 1):
                try:
                    print(f"  [RUN {run_idx}/{args.runs}] attempt {attempt}/{args.max_retries}...")
                    record = run_single_iteration(
                        orchestrator,
                        case,
                        run_idx,
                        args.input_price_per_1m,
                        args.output_price_per_1m,
                    )
                    ex = record.get("exchange_rate_used", {})
                    rates = ex.get("rates", {})
                    eur_str = f"EUR={rates.get('EUR_DZD', 'N/A')}" if rates else "rates=N/A"
                    ref_tag = " [REFRESHED]" if ex.get("refreshed_during_run") else ""
                    print(
                        f"    -> total={record['grand_total_dzd']:,} DZD | "
                        f"time={record['wall_clock_runtime_s']}s | "
                        f"tokens={record['gemini_api_usage']['total_tokens']:,} | "
                        f"est=${record['gemini_api_usage']['estimated_usd_cost']:.4f} | "
                        f"{eur_str} ({ex.get('source', 'N/A')}, {ex.get('date', 'N/A')}){ref_tag}"
                    )
                    break
                except Exception as exc:
                    print(f"    [WARN] Attempt {attempt} failed: {exc}")
                    if attempt < args.max_retries:
                        time.sleep(max(10.0, args.sleep))
                    else:
                        record = {
                            "case_id": cid,
                            "vehicle": f"{case['car']} ({case['year']})",
                            "run_number": run_idx,
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                            "date_local": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "status": "error",
                            "error": str(exc),
                        }

            if record is not None:
                archive["runs"] = [
                    r for r in archive["runs"]
                    if not (r.get("case_id") == cid and int(r.get("run_number", -1)) == run_idx)
                ]
                archive["runs"].append(record)
                archive["summary"] = compute_summary_statistics(cases, archive["runs"])
                save_archive(args.output, archive)

            if args.sleep > 0:
                time.sleep(args.sleep)

    archive["summary"] = compute_summary_statistics(cases, archive["runs"])
    save_archive(args.output, archive)
    print_summary(archive["summary"])
    print(f"\nSaved archive to: {args.output}")


if __name__ == "__main__":
    main()
