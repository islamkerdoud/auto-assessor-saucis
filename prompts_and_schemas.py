"""
Agent prompts and structured output schemas for the assessment pipeline.

Agents:
  A — Deterministic Classifier (pure Python, see classifier.py)
  B — Replacement Part Procurement (Gemini + Search, 2-pass + range verification)
  C — Exchange Rate Search (Gemini + Search, 2-pass, conditional)
  D — Repair/Paint Cost Estimation (Gemini, no search)
  Final — Professional Report Generation (Gemini, no search)

Price verification flow (B2):
  After B searches prices and C converts to DZD, we ask Gemini for expected
  price ranges per part. Python filters prices outside range ± 25%, then
  retries search up to 3 times for parts with no surviving prices.
"""

import typing_extensions as typing


# =============================================================
# AGENT B — Replacement Parts Procurement (Search + Text → JSON)
# =============================================================

PROCUREMENT_SEARCH_PROMPT = """\
You are an expert auto parts price researcher.

Find replacement part prices for a {car_model} ({car_year}).

IMPORTANT RULES:
- For EACH part below, find AT LEAST 10 prices from as many different sources as possible.
- Search BROADLY across the entire web in multiple languages:
  • French: "{car_model} [part name FR] prix neuf" / "pièce de rechange {car_model}"
  • English: "{car_model} {car_year} [part name EN] price" / "replacement part"
  • Arabic: "{car_model} [part name AR] سعر" / "قطع غيار"
- Cover ALL market types:
  • New OEM parts (official brand parts)
  • New aftermarket parts (compatible / generic)
  • Used parts (occasion / مستعمل)
- Search across ALL regions and websites you can find — do not limit yourself.
- CURRENCY RESTRICTION: Only report prices in these currencies:
  DZD, EUR, USD, CNY, GBP, CAD, AED
  If you find a price in any other currency (RUB, UAH, TRY, etc.), SKIP it entirely.
- Do NOT convert currencies yourself — just report what you find.
- If a price looks unrealistically low or high, mention your concern but still report it.
- Include the source website or store name for each price.
- MORE prices = BETTER. Try to exceed 10 per part.

Parts to search:
{parts_list}

For each part, list ALL prices you found with:
  Part name -> Price (currency) -> Source -> Market region -> New/Used/Aftermarket
"""

# Retry variant: uses different language emphasis to get different results
PROCUREMENT_RETRY_SEARCH_PROMPT = """\
You are an expert auto parts price researcher. A previous search did not return \
acceptable prices for some parts. Search AGAIN with DIFFERENT sources and search terms.

Vehicle: {car_model} ({car_year})

IMPORTANT — USE DIFFERENT SEARCH TERMS THAN BEFORE:
- Try Arabic-first searches: "{car_model} {part_name_ar} سعر قطعة غيار"
- Try French automotive sites: "pièce auto {car_model} {part_name_fr} tarif"
- Try price comparison sites, forums, and classified ads
- Search for BOTH new and used prices
- Find AT LEAST 10 prices per part from different sources.
- CURRENCY RESTRICTION: Only report prices in these currencies:
  DZD, EUR, USD, CNY, GBP, CAD, AED
  SKIP any prices in other currencies (RUB, UAH, TRY, etc.).

Expected price range for reference (so you know what's reasonable):
{expected_ranges}

Parts that need re-searching:
{parts_list}

For each part, list ALL prices you found with:
  Part name -> Price (currency) -> Source -> Market region -> New/Used/Aftermarket
"""

PROCUREMENT_FORMAT_PROMPT = """\
Extract ALL the prices from the research below into structured JSON.

IMPORTANT: You MUST map each price to one of the original part keys searched.
Allowed part keys:
{allowed_keys}

Rules:
- The "part" field in the JSON MUST be exactly one of the allowed part keys listed above. Do not use custom names or subpart names. Map any specific found subparts/names to their closest allowed part key.
- Each price entry needs: "region", "price" (number), "currency" (ISO code), "source"
- Include EVERY price mentioned, even if flagged as suspicious.
  For suspicious prices, prefix region with "[SUSPECT] "
- Do NOT invent prices that are not in the analysis.
- Do NOT skip any prices.

Raw Analysis:
{raw_analysis}
"""


class PriceEntry(typing.TypedDict):
    region: str
    price: float
    currency: str
    source: str


class ProcurementItem(typing.TypedDict):
    part: str
    prices: list[PriceEntry]


class ProcurementOutput(typing.TypedDict):
    procurement_plan: list[ProcurementItem]


# =============================================================
# AGENT B2 — Price Range Estimation (LLM knowledge, no search)
# =============================================================

PRICE_RANGE_PROMPT = """\
You are an expert on automotive parts pricing in the Algerian market.

For the vehicle: {car_model} ({car_year})

Estimate the REALISTIC price range in Algerian Dinar (DZD) for each of the \
following replacement parts. Consider:
- The Algerian market (both official and parallel import channels)
- New aftermarket parts (most common in Algeria, not necessarily OEM)
- Current market conditions (2024-2025 price levels)
- The car's segment: budget (Lifan, Chery), mid-range (Peugeot, Renault, Hyundai), \
  or premium (VW Golf, BMW, Mercedes)

For each part, provide:
- min_dzd: the lowest realistic price (aftermarket / used in good condition)
- max_dzd: the highest realistic price (new OEM or high-quality aftermarket)
- reasoning: one sentence explaining your estimate

Parts to estimate:
{parts_list}
"""


class PriceRangeItem(typing.TypedDict):
    part: str
    min_dzd: int
    max_dzd: int
    reasoning: str


class PriceRangeOutput(typing.TypedDict):
    price_ranges: list[PriceRangeItem]


# =============================================================
# AGENT C — Exchange Rate Search (conditional, 2-pass)
# =============================================================

EXCHANGE_RATE_SEARCH_PROMPT = """\
Find the current parallel market (marché parallèle / السوق الموازي) exchange rates \
for Algeria as of {current_date}.

I need the following rates (how many Algerian Dinars per 1 unit of foreign currency):
  - 1 EUR = ? DZD (parallel market rate)
  - 1 USD = ? DZD (parallel market rate)
  - 1 GBP = ? DZD (parallel market rate)
  - 1 CNY = ? DZD (parallel market rate)
  - 1 CAD = ? DZD (parallel market rate)
  - 1 AED = ? DZD (parallel market rate)

Search Algerian financial news sites and forums for the latest parallel market rates.
For CAD and AED, if parallel rates are not directly available, use the official \
Bank of Algeria rates or compute from EUR/USD cross rates.
Provide the rates you find, the source, and the date of the information.
"""

EXCHANGE_RATE_FORMAT_PROMPT = """\
Extract the parallel market exchange rates from the following research and format as JSON.

For each currency pair, provide the rate as a number (DZD per 1 unit of foreign currency).
Also include the source URL and the date the rate was observed.

Raw Research:
{raw_research}
"""


class ExchangeRates(typing.TypedDict):
    EUR_DZD: float
    USD_DZD: float
    GBP_DZD: float
    CNY_DZD: float
    CAD_DZD: float
    AED_DZD: float


class ExchangeRateOutput(typing.TypedDict):
    rates: ExchangeRates
    source: str
    source_url: str
    date_observed: str


# =============================================================
# AGENT D — Repair & Paint Cost Estimation (no search)
# =============================================================

REPAIR_ESTIMATE_PROMPT = """\
You are an expert Algerian auto body shop estimator with deep knowledge of \
carrosserie (body work) and painting costs in the Algerian market.

Estimate the repair costs in Algerian Dinar (DZD) for the following damaged parts \
on a {car_model} ({car_year}).

Consider these factors in your estimation:
  - Car segment: budget cars (Lifan, Chery) have cheaper labor than premium (Golf, BMW)
  - Part size category affects material/paint quantity needed
  - Damage coverage % affects labor time and complexity
  - Damage type determines the technique:
    • dent → tôlerie (metal work) + paint
    • scratch → sanding + paint
    • crack (non-structural) → filling/welding + paint

For each part, provide:
  - labor_cost_dzd: body work / tôlerie cost
  - paint_cost_dzd: painting cost (primer + base coat + clear coat)
  - total_repair_dzd: sum of labor + paint
  - reasoning: brief 1-sentence justification of your estimate

Parts to estimate:
{parts_list}
"""


class RepairEstimateItem(typing.TypedDict):
    part: str
    damage_type: str
    coverage_percent: float
    labor_cost_dzd: int
    paint_cost_dzd: int
    total_repair_dzd: int
    reasoning: str


class RepairEstimateOutput(typing.TypedDict):
    repair_plan: list[RepairEstimateItem]


# =============================================================
# FINAL AGENT — Report Generation (no search)
# =============================================================

REPORT_PROMPT = """\
You are a professional vehicle damage assessment report writer.

Generate a comprehensive English assessment report for the following vehicle damage evaluation.

CRITICAL: You receive pre-computed financial data. Do NOT recalculate any numbers. \
Use the exact values provided.

Vehicle: {car_model} ({car_year})

Assessment Data:
{assessment_data}

For each part in the final report, include:
  - part: the part name
  - decision: "Replace" or "Repair" or "Manual Review Required"
  - cost_dzd: the recommended cost in DZD (use recommended_dzd for replacements, \
    total_repair_dzd for repairs, 0 for review items)
  - market_comparison: Use the exact `market_comparison` value provided in the Assessment Data. Do not summarize, alter, or omit any details or currency conversions (e.g. keep "EUR 483 → 155,000 DZD (Europe)" exactly as is).
  - angle: which side of the car
  - warnings: any warnings or flags (override applied, price not found, etc.). \
    Empty string if none.

Also provide:
  - total_estimated_cost_dzd: the grand total (excluding flagged/review items)
  - report_narrative: a professional 3-5 sentence summary of the assessment, \
    mentioning the vehicle, number of parts assessed, key findings, and total estimate.
  - exchange_rate_info: brief note about the exchange rate used \
    (e.g. "EUR=272 DZD, USD=252 DZD, sourced from [source] on [date]")
"""


class FinalReportItem(typing.TypedDict):
    part: str
    decision: str
    cost_dzd: int
    market_comparison: str
    angle: str
    warnings: str


class FinalReportOutput(typing.TypedDict):
    final_report: list[FinalReportItem]
    total_estimated_cost_dzd: int
    report_narrative: str
    exchange_rate_info: str
