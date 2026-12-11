"""
Agent A — Deterministic Classifier (Pure Python, No LLM)

Classifies each damaged part as REPLACE, REPAIR, or MANUAL_REVIEW
using a rule tree based on damage type, coverage %, and part properties.
"""

import os
import json

# Load the parts registry once at module level
_CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config")

def _load_registry() -> dict:
    path = os.path.join(_CONFIG_DIR, "parts_registry.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

PARTS_REGISTRY = _load_registry()

# Damage types that always trigger replacement
REPLACE_TYPES = {"shatter", "broken_lamp", "flat_tire"}

# Damage types eligible for repair
REPAIR_TYPES = {"dent", "scratch"}

# Coverage threshold (%)
REPLACE_COVERAGE_THRESHOLD = 40.0


def get_part_info(part_name: str) -> dict:
    """Look up a part in the registry. Returns defaults if not found."""
    if part_name in PARTS_REGISTRY:
        return PARTS_REGISTRY[part_name]
    # Fallback for unknown parts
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
) -> dict:
    """
    Classify a single damaged part into REPLACE, REPAIR, or MANUAL_REVIEW.
    
    Args:
        part_name: YOLO class name (e.g. 'front-door')
        damage_type: damage class (e.g. 'dent', 'scratch', 'shatter', 'crack')
        coverage_percent: damage coverage as percentage (0-100)
        expert_override: optional HITL override ('REPLACE' or 'REPAIR')
    
    Returns:
        dict with 'action', 'coverage_for_pricing', 'size_category',
        'install_cost_dzd', 'warning' (if any), 'override_applied'
    """
    info = get_part_info(part_name)
    size = info["size"]
    structural = info["structural"]
    install_cost = info["install_cost_dzd"]
    
    damage_lower = damage_type.lower().strip()
    
    # --- Deterministic Rule Tree ---
    if damage_lower in REPLACE_TYPES:
        auto_action = "REPLACE"
    elif coverage_percent > REPLACE_COVERAGE_THRESHOLD:
        auto_action = "REPLACE"
    elif damage_lower == "crack":
        # Cracked structural parts (windshields, pillars) must be replaced
        if structural:
            auto_action = "REPLACE"
        else:
            auto_action = "REPAIR"
    elif damage_lower in REPAIR_TYPES:
        auto_action = "REPAIR"
    else:
        auto_action = "MANUAL_REVIEW"
    
    # --- Handle HITL Override ---
    warning = None
    override_applied = False
    coverage_for_pricing = coverage_percent
    
    if expert_override is not None:
        override_upper = expert_override.upper()
        if override_upper != auto_action:
            override_applied = True
            
            if override_upper == "REPAIR" and coverage_percent > REPLACE_COVERAGE_THRESHOLD:
                # Expert forces REPAIR on high-damage part — cap coverage for pricing
                coverage_for_pricing = REPLACE_COVERAGE_THRESHOLD
                warning = (
                    f"Expert override: original coverage {coverage_percent:.1f}% exceeds "
                    f"repair threshold ({REPLACE_COVERAGE_THRESHOLD}%). "
                    f"Pricing capped at {REPLACE_COVERAGE_THRESHOLD}%."
                )
            elif override_upper == "REPLACE" and coverage_percent <= 15:
                # Expert forces REPLACE on minor damage
                warning = (
                    f"Expert override: coverage is only {coverage_percent:.1f}%. "
                    f"Replacement may not be cost-effective."
                )
            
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


def classify_all(damages: list[dict]) -> dict:
    """
    Classify all damaged parts from the YOLO payload.
    
    Args:
        damages: list of dicts with keys:
            part, type, damage_coverage_percent, angle
    
    Returns:
        {
            'replace_parts': [...],
            'repair_parts': [...],
            'review_parts': [...]
        }
    """
    replace_parts = []
    repair_parts = []
    review_parts = []
    
    for dmg in damages:
        part_name = dmg["part"]
        damage_type = dmg["type"]
        coverage = dmg.get("damage_coverage_percent", 0)
        angle = dmg.get("angle", "unknown")
        
        result = classify_part(part_name, damage_type, coverage)
        
        info = get_part_info(part_name)
        
        entry = {
            "part": part_name,
            "damage_type": damage_type,
            "coverage_percent": coverage,
            "coverage_for_pricing": result["coverage_for_pricing"],
            "angle": angle,
            "size_category": result["size_category"],
            "structural": result["structural"],
            "install_cost_dzd": result["install_cost_dzd"],
            "warning": result["warning"],
            "override_applied": result["override_applied"],
            # Trilingual names for Agent B search
            "name_en": info["en"],
            "name_fr": info["fr"],
            "name_ar": info["ar"],
        }
        
        action = result["action"]
        if action == "REPLACE":
            replace_parts.append(entry)
        elif action == "REPAIR":
            repair_parts.append(entry)
        else:
            review_parts.append(entry)
    
    return {
        "replace_parts": replace_parts,
        "repair_parts": repair_parts,
        "review_parts": review_parts,
    }
