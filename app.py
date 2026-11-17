"""
Coffee Leaf Disease Diagnostic System
======================================
Precision Agronomic Diagnostic Intelligence Platform for Kenyan Coffee Smallholders.

Stage 1 - Quality & Sensor Gate : Evaluates image resolution, illumination, and contrast.
Stage 2 - Foliar Health Classifier: Binary triage categorizing foliage as Healthy or Unhealthy (Pathology/Stress).

Built with Streamlit + MobileNetV2 (TFLite Edge Runtime).
Dedan Kimathi University of Technology (DeKUT) — School of Engineering.
Department of Electrical & Electronics Engineering — ETI 4210 Machine Learning.
"""

import os
import json
import numpy as np
from PIL import Image, ImageOps
import streamlit as st

# ─────────────────────────────────────────────────────────────
#  PAGE CONFIGURATION
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Coffee Leaf Disease Diagnostic System",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
#  INLINE VECTOR SVG ICONS (Zero emojis, crisp at all scales)
# ─────────────────────────────────────────────────────────────
SVG_LEAF = '<svg class="icon icon-green" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z"/><path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/></svg>'
SVG_SHIELD_OK = '<svg class="icon icon-green" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>'
SVG_ALERT_SICK_CRIT = '<svg class="icon icon-red" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="7.86 2 16.14 2 22 7.86 22 16.14 16.14 22 7.86 22 2 16.14 2 7.86 7.86 2"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>'
SVG_ALERT_SICK_MOD = '<svg class="icon icon-amber" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
SVG_CHECK = '<svg class="icon icon-green" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>'
SVG_X = '<svg class="icon icon-red" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>'
SVG_CAMERA = '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/></svg>'
SVG_DIAG = '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>'
SVG_GEAR = '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1 0 2.83 2 2 0 0 1-2.83 0l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-2 2 2 2 0 0 1-2-2v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83 0 2 2 0 0 1 0-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1-2-2 2 2 0 0 1 2-2h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 0-2.83 2 2 0 0 1 2.83 0l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 2-2 2 2 0 0 1 2 2v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 0 2 2 0 0 1 0 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 2 2 2 2 0 0 1-2 2h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>'
SVG_INFO = '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>'

# ─────────────────────────────────────────────────────────────
#  DARK MODE PROFESSIONAL DESIGN SYSTEM (CSS)
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg-main: #0e1117;
    --bg-card: #161b22;
    --bg-card-sub: #1c2128;
    --border-color: #30363d;
    --border-subtle: #21262d;
    
    --text-primary: #e6edf3;
    --text-secondary: #8b949e;
    --text-muted: #6e7681;
    
    --accent-green: #2ea043;
    --accent-green-bright: #3fb950;
    --accent-green-bg: rgba(46, 160, 67, 0.15);
    --accent-green-border: rgba(63, 185, 80, 0.4);
    
    --accent-red: #f85149;
    --accent-red-bg: rgba(248, 81, 73, 0.15);
    --accent-red-border: rgba(248, 81, 73, 0.4);
    
    --accent-amber: #d29922;
    --accent-amber-bg: rgba(210, 153, 34, 0.15);
    --accent-amber-border: rgba(210, 153, 34, 0.4);

    --accent-blue: #58a6ff;
    --accent-blue-bg: rgba(56, 139, 253, 0.12);
    --accent-blue-border: rgba(56, 139, 253, 0.35);
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text-primary);
}

/* ── Icon Utility ── */
.icon {
    width: 16px;
    height: 16px;
    display: inline-block;
    vertical-align: -2.5px;
    stroke: currentColor;
    flex-shrink: 0;
}
.icon-green { stroke: var(--accent-green-bright); }
.icon-red   { stroke: var(--accent-red); }
.icon-amber { stroke: var(--accent-amber); }

/* ── Hero Header ── */
.hero-title {
    font-size: 2rem;
    font-weight: 800;
    color: var(--accent-green-bright);
    letter-spacing: -0.02em;
    margin-bottom: 0.25rem;
    display: flex;
    align-items: center;
    gap: 0.6rem;
}
.hero-subtitle {
    font-size: 0.88rem;
    color: var(--text-secondary);
    font-weight: 400;
    margin-bottom: 1.5rem;
    line-height: 1.5;
}

/* ── Section Titles ── */
.col-title {
    font-size: 1.15rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 0.85rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

/* ── Empty State Blue Card (Matching Screenshot) ── */
.empty-status-card {
    background: var(--accent-blue-bg);
    border: 1px solid var(--accent-blue-border);
    border-radius: 8px;
    padding: 1.25rem 1.4rem;
    color: #93c5fd;
    font-size: 0.92rem;
    line-height: 1.55;
    display: flex;
    align-items: flex-start;
    gap: 0.75rem;
    margin-top: 0.2rem;
}
.empty-status-icon {
    margin-top: 2px;
    flex-shrink: 0;
}

/* ── Stage Indicator Pills ── */
.stage-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.25rem 0.85rem;
    border-radius: 9999px;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 0.6rem;
}
.stage-passed {
    background: var(--accent-green-bg);
    color: var(--accent-green-bright);
    border: 1px solid var(--accent-green-border);
}
.stage-failed {
    background: var(--accent-red-bg);
    color: var(--accent-red);
    border: 1px solid var(--accent-red-border);
}

/* ── Health Status Banner (HEALTHY vs SICK) ── */
.health-status-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.82rem;
    font-weight: 800;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    padding: 0.35rem 0.85rem;
    border-radius: 6px;
    margin-bottom: 0.6rem;
}
.status-healthy {
    background: var(--accent-green-bg);
    color: var(--accent-green-bright);
    border: 1px solid var(--accent-green-border);
}
.status-sick {
    background: var(--accent-red-bg);
    color: var(--accent-red);
    border: 1px solid var(--accent-red-border);
}

/* ── Result Diagnostic Card ── */
.result-card {
    border-radius: 12px;
    padding: 1.35rem 1.5rem;
    margin-bottom: 1rem;
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    box-shadow: 0 4px 16px rgba(0,0,0,0.25);
}
.result-card-healthy {
    border-left: 5px solid var(--accent-green-bright);
}
.result-card-unhealthy, .result-card-disease-crit {
    border-left: 5px solid var(--accent-red);
}
.result-card-disease-mod {
    border-left: 5px solid var(--accent-amber);
}

.result-card-reject {
    border-left: 5px solid var(--accent-amber);
    background: var(--bg-card);
}

.result-condition-title {
    font-size: 1.35rem;
    font-weight: 800;
    color: #ffffff;
    line-height: 1.2;
    margin-bottom: 0.2rem;
}
.result-scientific {
    font-size: 0.85rem;
    color: var(--text-secondary);
    font-style: italic;
    margin-bottom: 0.4rem;
}
.result-severity-text {
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--text-primary);
}

.score-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.3rem;
    font-weight: 800;
    line-height: 1;
}
.score-healthy { color: var(--accent-green-bright); }
.score-danger  { color: var(--accent-red); }
.score-warn    { color: var(--accent-amber); }

.score-sublabel {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--text-secondary);
    margin-top: 0.25rem;
}

/* ── Dark Distribution Meter Bars ── */
.distribution-box {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 10px;
    padding: 1rem 1.25rem;
    margin: 0.9rem 0;
}
.meter-row {
    margin-bottom: 0.7rem;
}
.meter-row:last-child {
    margin-bottom: 0;
}
.meter-header {
    display: flex;
    justify-content: space-between;
    font-size: 0.82rem;
    margin-bottom: 0.3rem;
}
.meter-name {
    font-weight: 600;
    color: var(--text-primary);
    display: flex;
    align-items: center;
    gap: 0.45rem;
}
.meter-category-tag {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    padding: 0.1rem 0.4rem;
    border-radius: 4px;
}
.tag-healthy { background: var(--accent-green-bg); color: var(--accent-green-bright); }
.tag-sick    { background: var(--accent-red-bg); color: var(--accent-red); }

.meter-pct {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
    color: var(--text-primary);
}
.meter-track {
    background: #21262d;
    height: 7px;
    border-radius: 9999px;
    overflow: hidden;
}
.meter-fill {
    height: 100%;
    border-radius: 9999px;
}
.meter-fill-healthy   { background: var(--accent-green-bright); }
.meter-fill-unhealthy { background: var(--accent-red); }
.meter-fill-rust      { background: var(--accent-red); }
.meter-fill-spot      { background: var(--accent-amber); }

/* ── Advisory Cards ── */
.advisory-card {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 10px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.75rem;
}
.advisory-title {
    font-size: 0.8rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: var(--text-primary);
    margin-bottom: 0.4rem;
    padding-bottom: 0.35rem;
    border-bottom: 1px solid var(--border-subtle);
    display: flex;
    align-items: center;
    gap: 0.45rem;
}
.advisory-body {
    font-size: 0.85rem;
    color: #c9d1d9;
    line-height: 1.6;
}

/* ── Image Telemetry HUD ── */
.hud-strip {
    background: #0d1117;
    border: 1px solid var(--border-color);
    border-radius: 8px;
    padding: 0.55rem 0.8rem;
    margin-top: 0.6rem;
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.5rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
}
.hud-label {
    font-size: 0.65rem;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.1rem;
}
.hud-value {
    font-weight: 600;
    color: var(--text-primary);
}

/* ── Dark Table ── */
.dark-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
    color: var(--text-primary);
}
.dark-table td {
    padding: 0.4rem 0;
    border-bottom: 1px solid var(--border-subtle);
}
.dark-table td:first-child {
    color: var(--text-secondary);
    width: 45%;
}
.dark-table td:last-child {
    font-weight: 600;
}

/* ── Sidebar Category Row ── */
.sidebar-category-row {
    display: flex;
    align-items: flex-start;
    gap: 0.55rem;
    padding: 0.45rem 0;
    font-size: 0.82rem;
    border-bottom: 1px solid var(--border-subtle);
}
.sidebar-category-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-top: 5px;
    flex-shrink: 0;
}

/* ── Footer ── */
.footer-text {
    text-align: center;
    color: var(--text-secondary);
    font-size: 0.8rem;
    margin-top: 2.5rem;
    padding-bottom: 1.5rem;
    line-height: 1.65;
    border-top: 1px solid var(--border-subtle);
    padding-top: 1.2rem;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  DISEASE KNOWLEDGE BASE (Classified into HEALTHY & UNHEALTHY)
# ─────────────────────────────────────────────────────────────
DISEASE_INFO = {

    "healthy": {
        "category":      "HEALTHY",
        "category_tag":  "tag-healthy",
        "display_name":  "Healthy Coffee Foliage",
        "condition":     "Normal Asymptomatic Canopy",
        "scientific":    "Coffea arabica — Optimal Vigor",
        "severity":      "No Pathological Threat — Normal Foliar Health",
        "card_class":    "result-card-healthy",
        "score_class":   "score-healthy",
        "meter_fill":    "meter-fill-healthy",
        "status_class":  "status-healthy",
        "icon":          SVG_SHIELD_OK,
        "description": (
            "Leaf exhibits uniform chlorophyll pigmentation, intact epidermal cuticle layer, and absence "
            "of necrotic lesions, fungal sporulation pustules, chlorotic halos, or foliar blight. "
            "The plant canopy demonstrates sound physiological health."
        ),
        "cultural": (
            "Continue standard seasonal canopy management and desuckering to maintain light penetration "
            "and aerate the bush. Follow scheduled soil nutrient applications (NPK 17:17:17 / 20:10:10) "
            "and preserve soil pH within the optimal 6.0 – 6.5 range."
        ),
        "chemical": (
            "No chemical fungicide intervention is required at this time. Avoid unnecessary prophylactic sprays "
            "to protect natural phyllosphere microflora and beneficial insect populations."
        ),
    },

    "unhealthy": {
        "category":      "UNHEALTHY",
        "category_tag":  "tag-sick",
        "display_name":  "Unhealthy Foliage (Infection / Stress)",
        "condition":     "Foliar Pathology Detected",
        "scientific":    "Pathological Foliar Infection (e.g. Fungal / Nutrient)",
        "severity":      "Active Infection — Immediate Phytosanitary Action Required",
        "card_class":    "result-card-unhealthy",
        "score_class":   "score-danger",
        "meter_fill":    "meter-fill-unhealthy",
        "status_class":  "status-sick",
        "icon":          SVG_ALERT_SICK_CRIT,
        "description": (
            "Leaf exhibits diagnostic abnormalities including chlorotic yellowing, necrotic lesions, "
            "fungal sporulation pustules (such as coffee leaf rust), or cercospora brown eye spots. "
            "The condition impairs photosynthetic efficiency and poses a risk of progressive defoliation."
        ),
        "cultural": (
            "Conduct immediate field scouting across nearby bushes to determine infection perimeter. "
            "Prune heavily blighted lateral branches immediately to enhance canopy aeration and lower humidity. "
            "Rake and compost fallen infected leaves. Verify balanced NPK fertilisation (especially potassium) "
            "to build cellular resistance."
        ),
        "chemical": (
            "Apply protective copper-based fungicides (Copper Oxychloride 50% WP at 0.5–0.7% w/v, approx 140g per 20L knapsack) "
            "before onset of seasonal rains. If active pustules or severe lesions are observed, consult your local KALRO/KCRI "
            "extension officer for curative systemic fungicide (e.g. Bayleton / azoxystrobin) application."
        ),
    },

    # Aliases for backward compatibility with 3-class datasets
    "leaf_rust": {
        "category":      "UNHEALTHY",
        "category_tag":  "tag-sick",
        "display_name":  "Unhealthy (Coffee Leaf Rust)",
        "condition":     "Critical Fungal Infection",
        "scientific":    "Hemileia vastatrix",
        "severity":      "Critical Risk — Highly Contagious Fungal Pathogen",
        "card_class":    "result-card-unhealthy",
        "score_class":   "score-danger",
        "meter_fill":    "meter-fill-unhealthy",
        "status_class":  "status-sick",
        "icon":          SVG_ALERT_SICK_CRIT,
        "description": (
            "Characterized by bright powdery orange-yellow urediniospore pustules on the lower leaf surface "
            "(abaxial side), causing progressive chlorosis, premature defoliation, and severe berry drop."
        ),
        "cultural": (
            "Prune infected branches immediately after harvest to improve canopy aeration. Prioritise certified "
            "rust-resistant cultivars (Ruiru 11, Batian) recommended by KCRI."
        ),
        "chemical": (
            "Apply preventive copper-based fungicides (Copper Oxychloride 50% WP at 0.5–0.7% w/v) before seasonal rains. "
            "During active outbreaks, apply systemic triazole fungicides under guidance of an extension officer."
        ),
    },

    "brown_eye_spot": {
        "category":      "UNHEALTHY",
        "category_tag":  "tag-sick",
        "display_name":  "Unhealthy (Brown Eye Spot)",
        "condition":     "Cercospora Fungal Lesions",
        "scientific":    "Cercospora coffeicola",
        "severity":      "Moderate Threat — Fungal Lesions & Nutritional Stress",
        "card_class":    "result-card-unhealthy",
        "score_class":   "score-warn",
        "meter_fill":    "meter-fill-unhealthy",
        "status_class":  "status-sick",
        "icon":          SVG_ALERT_SICK_MOD,
        "description": (
            "Circular brown necrotic lesions with a distinctive grey center and yellow halo, predominantly on leaf margins. "
            "Worsens under nitrogen deficiency, water stress, and unshaded conditions."
        ),
        "cultural": (
            "Correct soil nutrient deficiencies (ensure nitrogen and potassium). Improve canopy light penetration by pruning. "
            "Remove and compost fallen infected leaves."
        ),
        "chemical": (
            "Apply copper-based or chlorothalonil fungicides at first symptom appearance. For severe infections, "
            "systemic strobilurin fungicides give curative action."
        ),
    },
}


# ─────────────────────────────────────────────────────────────
#  MODEL INITIALIZATION & ENGINE LOADING
# ─────────────────────────────────────────────────────────────
def _resolve_path(candidates: list[str]) -> str | None:
    for path in candidates:
        if os.path.exists(path):
            return path
    return None

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(APP_DIR, "models")

TFLITE_PATH = _resolve_path([
    os.path.join(MODELS_DIR, "coffee_leaf_model.tflite"),
    os.path.join(MODELS_DIR, "coffee_leaf_disease_model.tflite"),
    os.path.join(APP_DIR, "coffee_leaf_model.tflite"),
    os.path.join(APP_DIR, "coffee_leaf_disease_model.tflite"),
])
KERAS_PATH = _resolve_path([
    os.path.join(MODELS_DIR, "coffee_leaf_model_final.keras"),
    os.path.join(MODELS_DIR, "coffee_leaf_disease_mobilenetv2_final.keras"),
    os.path.join(MODELS_DIR, "best_coffee_model.keras"),
    os.path.join(APP_DIR, "coffee_leaf_model_final.keras"),
    os.path.join(APP_DIR, "coffee_leaf_disease_mobilenetv2_final.keras"),
])
LABELS_PATH = _resolve_path([
    os.path.join(MODELS_DIR, "class_labels.json"),
    os.path.join(APP_DIR, "class_labels.json"),
])

DEFAULT_CLASSES = ["healthy", "unhealthy"]


@st.cache_data(show_spinner=False)
def load_model_metadata() -> dict:
    meta = {
        "classes": DEFAULT_CLASSES,
        "decision_threshold": 0.07,
    }
    if LABELS_PATH:
        try:
            with open(LABELS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                classes = data.get("classes", DEFAULT_CLASSES)
                if (isinstance(classes, list) and classes
                        and all(isinstance(c, str) for c in classes)
                        and len(classes) == len(set(classes))
                        and all(c in DISEASE_INFO for c in classes)):
                    meta["classes"] = classes
                if "decision_threshold" in data:
                    try:
                        meta["decision_threshold"] = float(data["decision_threshold"])
                    except Exception:
                        pass
        except Exception:
            pass
    return meta


MODEL_META = load_model_metadata()
DEFAULT_THRESHOLD = float(MODEL_META.get("decision_threshold", 0.07))


def load_class_names() -> list[str]:
    return MODEL_META.get("classes", DEFAULT_CLASSES)


@st.cache_resource(show_spinner=False)
def load_tflite_runtime():
    if not TFLITE_PATH:
        return None
    try:
        from ai_edge_litert.interpreter import Interpreter
        interp = Interpreter(model_path=TFLITE_PATH)
        interp.allocate_tensors()
        return ("LiteRT CPU Delegate", interp)
    except Exception:
        pass
    try:
        import tensorflow as tf
        interp = tf.lite.Interpreter(model_path=TFLITE_PATH)
        interp.allocate_tensors()
        return ("TF Lite Delegate", interp)
    except Exception:
        pass
    try:
        import tflite_runtime.interpreter as tflite
        interp = tflite.Interpreter(model_path=TFLITE_PATH)
        interp.allocate_tensors()
        return ("tflite_runtime", interp)
    except Exception:
        pass
    return None


@st.cache_resource(show_spinner=False)
def load_keras_runtime():
    if not KERAS_PATH:
        return None
    try:
        import tensorflow as tf
        return tf.keras.models.load_model(KERAS_PATH)
    except Exception:
        return None


CLASS_NAMES   = load_class_names()
tflite_engine = load_tflite_runtime()
keras_engine  = load_keras_runtime()


# ─────────────────────────────────────────────────────────────
#  TELEMETRY & INFERENCE FUNCTIONS
# ─────────────────────────────────────────────────────────────
def compute_image_telemetry(pil_img: Image.Image) -> dict:
    img_rgb = pil_img.convert("RGB")
    arr = np.array(img_rgb, dtype=np.float32)
    w, h = pil_img.size

    mean_brightness = float(np.mean(arr))
    contrast_std    = float(np.std(arr))
    r_mean = float(np.mean(arr[:, :, 0]))
    g_mean = float(np.mean(arr[:, :, 1]))
    b_mean = float(np.mean(arr[:, :, 2]))

    res_ok = (w >= 80 and h >= 80)
    exp_ok = (20.0 <= mean_brightness <= 240.0)
    var_ok = (contrast_std >= 8.0)
    is_valid = res_ok and exp_ok and var_ok

    rejection_msg = ""
    if not res_ok:
        rejection_msg = f"Image is too small ({w}×{h} px). Please capture a closer photo (minimum 80×80 px)."
    elif mean_brightness < 20.0:
        rejection_msg = "Image is too dark. Move to a well-lit area or use flash."
    elif mean_brightness > 240.0:
        rejection_msg = "Image is overexposed (too bright). Avoid direct glare on the lens."
    elif not var_ok:
        rejection_msg = "Image appears blank or completely covered. Check the camera lens."

    return {
        "width": w,
        "height": h,
        "mean_brightness": mean_brightness,
        "contrast_std": contrast_std,
        "r_mean": r_mean,
        "g_mean": g_mean,
        "b_mean": b_mean,
        "is_valid": is_valid,
        "rejection_msg": rejection_msg,
    }


def preprocess_tensor(pil_image: Image.Image) -> np.ndarray:
    img = pil_image.convert("RGB").resize((224, 224))
    arr = np.array(img, dtype=np.float32)
    arr = (arr / 127.5) - 1.0
    return np.expand_dims(arr, axis=0)


def execute_inference(input_tensor: np.ndarray, engine_choice: str) -> np.ndarray:
    if engine_choice == "tflite" and tflite_engine:
        _, interp = tflite_engine
        in_det = interp.get_input_details()
        out_det = interp.get_output_details()
        input_detail = in_det[0]
        model_input = input_tensor

        expected_shape = tuple(int(v) for v in input_detail["shape"])
        if all(v > 0 for v in expected_shape) and tuple(model_input.shape) != expected_shape:
            raise ValueError(
                f"Model expects input shape {expected_shape}, received {tuple(model_input.shape)}."
            )

        input_dtype = np.dtype(input_detail["dtype"])
        if np.issubdtype(input_dtype, np.integer):
            scale, zero_point = input_detail.get("quantization", (0.0, 0))
            if not scale:
                raise ValueError("Integer model input lacks quantization scale.")
            quantized = np.rint(model_input / scale + zero_point)
            limits = np.iinfo(input_dtype)
            model_input = np.clip(quantized, limits.min, limits.max).astype(input_dtype)
        else:
            model_input = model_input.astype(input_dtype, copy=False)

        interp.set_tensor(input_detail["index"], model_input)
        interp.invoke()
        output = interp.get_tensor(out_det[0]["index"])
        output_detail = out_det[0]

        if np.issubdtype(output.dtype, np.integer):
            scale, zero_point = output_detail.get("quantization", (0.0, 0))
            if not scale:
                raise ValueError("Integer model output lacks quantization scale.")
            output = (output.astype(np.float32) - zero_point) * scale

        return normalize_probabilities(output)

    if engine_choice == "keras" and keras_engine:
        return normalize_probabilities(keras_engine.predict(input_tensor, verbose=0))

    raise RuntimeError("No active classification engine loaded.")


def normalize_probabilities(output: np.ndarray) -> np.ndarray:
    raw_scores = np.asarray(output, dtype=np.float32).reshape(-1)
    if not np.all(np.isfinite(raw_scores)):
        raise ValueError("Model produced non-finite score values.")

    total = float(np.sum(raw_scores))
    if np.all(raw_scores >= 0.0) and np.all(raw_scores <= 1.0) and np.isclose(total, 1.0, atol=0.05):
        probs = raw_scores / total
    else:
        shifted = raw_scores - np.max(raw_scores)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores)

    # Seamless adaptation: if target CLASS_NAMES is 2 classes ["healthy", "unhealthy"]
    # but the currently loaded model on disk outputs 3 classes [brown_eye_spot (0), healthy (1), leaf_rust (2)]:
    if len(CLASS_NAMES) == 2 and len(probs) == 3:
        p_healthy = float(probs[1])
        p_unhealthy = float(probs[0] + probs[2])
        tot = p_healthy + p_unhealthy
        if tot > 0:
            return np.array([p_healthy / tot, p_unhealthy / tot], dtype=np.float32)
        return np.array([0.5, 0.5], dtype=np.float32)

    if len(probs) != len(CLASS_NAMES):
        raise ValueError(f"Output size {len(probs)} does not match class count {len(CLASS_NAMES)}.")

    return probs


# ─────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div style="display:flex;align-items:center;gap:0.6rem;margin-bottom:0.2rem;">
        {SVG_LEAF}
        <span style="font-size:1.15rem;font-weight:700;color:#ffffff;">Coffee Care AI</span>
    </div>
    <div style="font-size:0.75rem;color:#8b949e;margin-bottom:1.2rem;">
        ETI 4210 Machine Learning &middot; DeKUT Group 6
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<hr style="border:none;border-top:1px solid #30363d;margin:1rem 0;">', unsafe_allow_html=True)

    # ── Engine Selector ──
    st.markdown(f"""
    <div style="font-size:0.85rem;font-weight:700;color:#ffffff;display:flex;align-items:center;gap:0.4rem;margin-bottom:0.4rem;">
        {SVG_GEAR} Diagnostic Engine
    </div>
    """, unsafe_allow_html=True)

    available_engines = []
    engine_labels = {}

    if tflite_engine:
        available_engines.append("tflite")
        engine_labels["tflite"] = f"TFLite Edge ({tflite_engine[0]})"
    if keras_engine:
        available_engines.append("keras")
        engine_labels["keras"] = "MobileNetV2 Keras (Full)"
    if not available_engines:
        available_engines.append("demo")
        engine_labels["demo"] = "Preview only — model not installed"

    active_engine = st.selectbox(
        "Active Backend:",
        available_engines,
        format_func=lambda k: engine_labels[k],
    )

    if active_engine == "demo":
        st.markdown("""
        <div style="background:#1c2128;border:1px solid #d29922;border-radius:6px;padding:0.75rem;font-size:0.78rem;color:#d29922;margin-top:0.6rem;line-height:1.5;">
            <strong>Preview mode is active.</strong> No trained model could be loaded, so this app will not generate a diagnosis. Confirm model files in <code>models/</code>.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div style="display:inline-flex;align-items:center;gap:0.4rem;background:rgba(46,160,67,0.15);border:1px solid rgba(63,185,80,0.4);color:#3fb950;padding:0.25rem 0.6rem;border-radius:4px;font-size:0.75rem;font-weight:600;margin-top:0.4rem;">
            {SVG_CHECK} {engine_labels[active_engine]}
        </div>
        """, unsafe_allow_html=True)

    # ── Screening Sensitivity & Calibrated Threshold ──
    is_binary_app = (len(CLASS_NAMES) == 2 and "healthy" in CLASS_NAMES and "unhealthy" in CLASS_NAMES)
    if is_binary_app:
        st.markdown('<hr style="border:none;border-top:1px solid #30363d;margin:1.2rem 0;">', unsafe_allow_html=True)
        st.markdown(f"""
        <div style="font-size:0.85rem;font-weight:700;color:#ffffff;display:flex;align-items:center;gap:0.4rem;margin-bottom:0.4rem;">
            {SVG_GEAR} Disease Sensitivity
        </div>
        """, unsafe_allow_html=True)

        sensitivity_mode = st.selectbox(
            "Screening Policy:",
            [
                "Field Screening (Recommended)",
                "High Sensitivity (Catch Early Lesions)",
                "Strict Standard (50% Argmax)",
                "Custom Threshold Slider",
            ],
            index=0,
            help=(
                "Field Screening flags unhealthy foliage when disease probability exceeds the calibrated agricultural risk threshold. "
                "This prevents false negatives on early rust pustules or small brown eye spots."
            )
        )
        if sensitivity_mode == "Field Screening (Recommended)":
            active_threshold = DEFAULT_THRESHOLD * 100.0
        elif sensitivity_mode == "High Sensitivity (Catch Early Lesions)":
            active_threshold = 5.0
        elif sensitivity_mode == "Strict Standard (50% Argmax)":
            active_threshold = 50.0
        else:
            active_threshold = float(st.slider(
                "Unhealthy Threshold (%):",
                min_value=1.0,
                max_value=95.0,
                value=float(DEFAULT_THRESHOLD * 100.0),
                step=1.0
            ))

        st.caption(f"Flags **UNHEALTHY** if disease confidence &ge; **{active_threshold:.1f}%**")
    else:
        active_threshold = 50.0

    # ── Target Categories (Healthy vs Sick) ──
    st.markdown('<hr style="border:none;border-top:1px solid #30363d;margin:1.2rem 0;">', unsafe_allow_html=True)
    st.markdown(f"""
    <div style="font-size:0.85rem;font-weight:700;color:#ffffff;display:flex;align-items:center;gap:0.4rem;margin-bottom:0.4rem;">
        {SVG_DIAG} Target Categories
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="sidebar-category-row">
        <span class="sidebar-category-dot" style="background:#3fb950;"></span>
        <div>
            <strong style="color:#ffffff;">Healthy</strong><br>
            <span style="font-size:0.73rem;color:#8b949e;">Normal Uninfected Foliage</span>
        </div>
    </div>
    <div class="sidebar-category-row">
        <span class="sidebar-category-dot" style="background:#f85149;"></span>
        <div>
            <strong style="color:#ffffff;">Sick &middot; Coffee Leaf Rust</strong><br>
            <span style="font-size:0.73rem;color:#8b949e;">Hemileia vastatrix (Critical)</span>
        </div>
    </div>
    <div class="sidebar-category-row" style="border-bottom:none;">
        <span class="sidebar-category-dot" style="background:#d29922;"></span>
        <div>
            <strong style="color:#ffffff;">Sick &middot; Brown Eye Spot</strong><br>
            <span style="font-size:0.73rem;color:#8b949e;">Cercospora coffeicola (Moderate)</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Model Architecture Table ──
    st.markdown('<hr style="border:none;border-top:1px solid #30363d;margin:1.2rem 0;">', unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:0.85rem;font-weight:700;color:#ffffff;margin-bottom:0.5rem;">
        Model Architecture
    </div>
    <table class="dark-table">
        <tr><td>Backbone</td><td>MobileNetV2</td></tr>
        <tr><td>Pretrained On</td><td>ImageNet</td></tr>
        <tr><td>Input Size</td><td>224 &times; 224 &times; 3</td></tr>
        <tr><td>Categories</td><td>Healthy / Sick (3 Classes)</td></tr>
        <tr><td>Training</td><td>2-Phase Transfer Learning</td></tr>
    </table>
    """, unsafe_allow_html=True)

    # ── Team Roster ──
    st.markdown('<hr style="border:none;border-top:1px solid #30363d;margin:1.2rem 0;">', unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:0.85rem;font-weight:700;color:#ffffff;margin-bottom:0.5rem;">
        Project Team &middot; Group 6
    </div>
    <ul style="padding-left:1.1rem;margin:0;font-size:0.78rem;color:#c9d1d9;line-height:1.7;">
        <li><strong>Beverlyne Tanui</strong> — Data Collection</li>
        <li><strong>Blair Nduta</strong> — Data Preparation</li>
        <li><strong>Bruce Boge</strong> — Model Architecture</li>
        <li><strong>Hezron Nyakeruma</strong> — Evaluation & Tuning</li>
        <li><strong>Kilavi Musyoki</strong> — Deployment & Web App</li>
    </ul>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  MAIN APPLICATION HEADER (Green Hero Title matching screenshot)
# ─────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="hero-title">
    {SVG_LEAF} Coffee Leaf Disease Diagnostic System
</div>
<div class="hero-subtitle">
    Smart Precision Agriculture for Kenyan Smallholder Farmers &mdash; 
    Dedan Kimathi University of Technology &middot; ETI 4210 Machine Learning
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  TWO-COLUMN MAIN WORKSPACE (Step 1 Left, Step 2 Right)
# ─────────────────────────────────────────────────────────────
col_left, col_right = st.columns([1, 1], gap="large")

# ═════════════════════════════════════════════════════════════
#  LEFT COLUMN: STEP 1 — IMAGE INPUT
# ═════════════════════════════════════════════════════════════
with col_left:
    st.markdown(f"""
    <div class="col-title">
        {SVG_CAMERA} Step 1 &mdash; Provide a Leaf Photograph
    </div>
    """, unsafe_allow_html=True)

    input_mode = st.radio(
        "Image Input Mode:",
        ["Upload Photo", "Live Camera", "Demo Sample"],
        horizontal=True,
        label_visibility="collapsed",
    )

    selected_image = None
    sample_paths = {
        "Healthy — Normal Foliage Specimen":   os.path.join(APP_DIR, "sample_leaves", "healthy.jpg"),
        "Unhealthy — Leaf Rust Specimen":      os.path.join(APP_DIR, "sample_leaves", "leaf_rust.jpg"),
        "Unhealthy — Brown Eye Spot Specimen": os.path.join(APP_DIR, "sample_leaves", "brown_eye_spot.jpg"),
    }

    if input_mode == "Upload Photo":
        uploaded = st.file_uploader(
            "Upload a coffee leaf photo (JPG / PNG):",
            type=["jpg", "jpeg", "png"],
            help="Take a clear close-up of the leaf upper or lower surface, 15–30 cm from the leaf, in good natural light."
        )
        if uploaded:
            selected_image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")

    elif input_mode == "Live Camera":
        cam_photo = st.camera_input("Capture photo with your webcam or smartphone camera")
        if cam_photo:
            selected_image = ImageOps.exif_transpose(Image.open(cam_photo)).convert("RGB")

    else:
        st.markdown(
            '<div style="font-size:0.83rem;color:#8b949e;margin-bottom:0.4rem;">'
            'Choose a curated reference leaf specimen:'
            '</div>',
            unsafe_allow_html=True
        )
        chosen_sample = st.selectbox(
            "Select Reference Leaf:",
            list(sample_paths.keys()),
            label_visibility="collapsed"
        )
        demo_path = sample_paths[chosen_sample]

        if os.path.exists(demo_path):
            selected_image = ImageOps.exif_transpose(Image.open(demo_path)).convert("RGB")
        else:
            st.warning(f"Sample image not found at `{demo_path}`.")

    # ── IMAGE DISPLAY & TELEMETRY HUD ──
    if selected_image is not None:
        st.markdown('<hr style="border:none;border-top:1px solid #30363d;margin:1rem 0;">', unsafe_allow_html=True)
        st.image(
            selected_image,
            caption="Selected Leaf Photograph",
            use_container_width=True
        )

        telemetry = compute_image_telemetry(selected_image)
        st.markdown(f"""
        <div class="hud-strip">
            <div>
                <div class="hud-label">Resolution</div>
                <div class="hud-value">{telemetry['width']}&times;{telemetry['height']} px</div>
            </div>
            <div>
                <div class="hud-label">Brightness</div>
                <div class="hud-value">{telemetry['mean_brightness']:.1f} / 255</div>
            </div>
            <div>
                <div class="hud-label">Contrast &sigma;</div>
                <div class="hud-value">{telemetry['contrast_std']:.1f}</div>
            </div>
            <div>
                <div class="hud-label">R:G:B Ratio</div>
                <div class="hud-value">{telemetry['r_mean']:.0f}:{telemetry['g_mean']:.0f}:{telemetry['b_mean']:.0f}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════
#  RIGHT COLUMN: STEP 2 — DIAGNOSTIC VERDICT
# ═════════════════════════════════════════════════════════════
with col_right:
    st.markdown(f"""
    <div class="col-title">
        {SVG_DIAG} Step 2 &mdash; Diagnostic Verdict
    </div>
    """, unsafe_allow_html=True)

    if selected_image is None:
        # ── EXACT MATCH TO USER'S SCREENSHOT BLUE CARD (Zero emojis) ──
        st.markdown(f"""
        <div class="empty-status-card">
            <span class="empty-status-icon">{SVG_INFO}</span>
            <div>
                Upload, capture, or select a demo leaf photograph on the left to run the diagnostic.
            </div>
        </div>
        """, unsafe_allow_html=True)

    else:
        with st.spinner("Analysing foliar morphology, lesions, and spectral indices…"):
            telemetry = compute_image_telemetry(selected_image)

            # ── STAGE 1: BASIC IMAGE CHECKS ──
            st.markdown(
                '<div style="font-size:0.8rem;font-weight:700;text-transform:uppercase;color:#8b949e;margin-bottom:0.35rem;">'
                'Stage 1 &mdash; Basic image checks:'
                '</div>',
                unsafe_allow_html=True
            )

            if not telemetry["is_valid"]:
                st.markdown(f"""
                <span class="stage-pill stage-failed">
                    {SVG_X} Image Rejected
                </span>
                """, unsafe_allow_html=True)
                st.markdown(f"""
                <div class="result-card result-card-reject">
                    <strong style="color:#d29922;">Cannot process this photograph</strong><br><br>
                    {telemetry['rejection_msg']}<br><br>
                    <span style="color:#8b949e;font-size:0.83rem;">
                        Please retake the photo: hold your camera 15–30 cm from the leaf surface in good natural daylight.
                    </span>
                </div>
                """, unsafe_allow_html=True)

            else:
                st.markdown(f"""
                <span class="stage-pill stage-passed">
                    {SVG_CHECK} Image Accepted
                </span>
                """, unsafe_allow_html=True)
                st.caption(
                    "These checks cover image size, exposure and blank frames. They do not confirm that the photo contains a coffee leaf."
                )

                # ── STAGE 2: DISEASE CLASSIFICATION ──
                st.markdown(
                    '<div style="font-size:0.8rem;font-weight:700;text-transform:uppercase;color:#8b949e;margin:0.8rem 0 0.35rem 0;">'
                    'Stage 2 &mdash; Disease Classification:'
                    '</div>',
                    unsafe_allow_html=True
                )

                if active_engine == "demo":
                    st.info(
                        "The photo passed the basic image checks, but no trained classifier is installed. "
                        "Install the model files in `models/` to receive a result."
                    )
                else:
                    try:
                        input_tensor = preprocess_tensor(selected_image)
                        probabilities = execute_inference(input_tensor, active_engine)
                    except Exception as exc:
                        st.error(f"The model could not analyse this image: {exc}")
                    else:
                        is_binary = (len(CLASS_NAMES) == 2 and "healthy" in CLASS_NAMES and "unhealthy" in CLASS_NAMES)
                        screening_triggered = False

                        if is_binary:
                            h_idx = CLASS_NAMES.index("healthy")
                            u_idx = CLASS_NAMES.index("unhealthy")
                            p_healthy = float(probabilities[h_idx])
                            p_unhealthy = float(probabilities[u_idx])

                            thresh_fraction = active_threshold / 100.0
                            if p_unhealthy >= thresh_fraction:
                                top_idx = u_idx
                                pred_class = "unhealthy"
                                score = p_unhealthy * 100.0
                                if p_unhealthy < 0.50:
                                    screening_triggered = True
                            else:
                                top_idx = h_idx
                                pred_class = "healthy"
                                score = p_healthy * 100.0
                        else:
                            top_idx    = int(np.argmax(probabilities))
                            pred_class = CLASS_NAMES[top_idx]
                            score      = float(probabilities[top_idx]) * 100.0

                        info       = DISEASE_INFO.get(pred_class, {})

                        # Qualitative confidence advisory
                        if screening_triggered:
                            st.warning(
                                f"⚠️ **Agricultural Screening Alert**: Disease symptoms detected with **{score:.1f}% confidence**, "
                                f"exceeding your field screening risk threshold ({active_threshold:.1f}%). "
                                f"Although overall foliage is mostly green, localized foliar lesions or early fungal symptoms are detected. Close field scouting is recommended."
                            )
                        elif score < 60.0:
                            st.warning(
                                "Low model score. Treat this as inconclusive: retake a clear photo "
                                "and ask an agricultural extension officer to confirm. Do not change pesticide use based on this result alone."
                            )
                        elif score < 80.0:
                            st.info(
                                "Moderate model score. Use this as an early indication and confirm with another photo or an extension officer."
                            )

                        # ── PRIMARY VERDICT CARD (EXPLICIT HEALTH STATUS) ──
                        is_healthy = (info.get("category") == "HEALTHY")
                        health_label = "HEALTH STATUS: HEALTHY" if is_healthy else "HEALTH STATUS: UNHEALTHY"

                        st.markdown(f"""
                        <div class="result-card {info['card_class']}">
                            <div style="display:flex;justify-content:space-between;align-items:flex-start;">
                                <div>
                                    <div class="health-status-badge {info['status_class']}">
                                        {info['icon']} {health_label}
                                    </div>
                                    <div class="result-condition-title">{info['display_name']}</div>
                                    <div class="result-scientific">{info['scientific']}</div>
                                    <div class="result-severity-text">{info['severity']}</div>
                                </div>
                                <div style="text-align:right;">
                                    <div class="score-num {info['score_class']}">{score:.1f}%</div>
                                    <div class="score-sublabel">Model score</div>
                                </div>
                            </div>
                            <hr style="border:none;border-top:1px solid #30363d;margin:0.9rem 0;">
                            <div style="font-size:0.87rem;color:#c9d1d9;line-height:1.6;">
                                <strong>Signs associated with this category:</strong> {info['description']}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                        # ── DARK DISTRIBUTION CHART (HEALTHY vs SICK CATEGORIES) ──
                        st.markdown(
                            '<div style="font-size:0.8rem;font-weight:700;text-transform:uppercase;color:#8b949e;margin:1.1rem 0 0.35rem 0;">'
                            'Model Scores Across Categories:'
                            '</div>',
                            unsafe_allow_html=True
                        )

                        chart_rows = []
                        for i, cls in enumerate(CLASS_NAMES):
                            cls_info = DISEASE_INFO.get(cls, {})
                            cls_score = float(probabilities[i]) * 100.0
                            is_primary = (i == top_idx)
                            primary_badge = '<span style="font-size:0.65rem;color:#58a6ff;font-weight:700;margin-left:4px;">[PREDICTED]</span>' if is_primary else ''

                            chart_rows.append(f"""
                            <div class="meter-row">
                                <div class="meter-header">
                                    <span class="meter-name">
                                        <span class="meter-category-tag {cls_info['category_tag']}">{cls_info['category']}</span>
                                        {cls_info['display_name']} {primary_badge}
                                    </span>
                                    <span class="meter-pct">{cls_score:.1f}%</span>
                                </div>
                                <div class="meter-track">
                                    <div class="meter-fill {cls_info['meter_fill']}" style="width:{max(cls_score, 1.0):.1f}%;"></div>
                                </div>
                            </div>
                            """)

                        st.markdown(f"""
                        <div class="distribution-box">
                            {''.join(chart_rows)}
                        </div>
                        """, unsafe_allow_html=True)

                        # ── AGRONOMIC ADVISORY CARDS ──
                        st.markdown(
                            '<div style="font-size:0.8rem;font-weight:700;text-transform:uppercase;color:#8b949e;margin:1.1rem 0 0.4rem 0;">'
                            'Suggested Field Actions:'
                            '</div>',
                            unsafe_allow_html=True
                        )

                        adv1, adv2 = st.columns(2)
                        with adv1:
                            st.markdown(f"""
                            <div class="advisory-card">
                                <div class="advisory-title">{SVG_LEAF} Cultural &amp; Field Management</div>
                                <div class="advisory-body">{info['cultural']}</div>
                            </div>
                            """, unsafe_allow_html=True)
                        with adv2:
                            st.markdown(f"""
                            <div class="advisory-card">
                                <div class="advisory-title">{SVG_ALERT_SICK_CRIT} Chemical &amp; Biological Control</div>
                                <div class="advisory-body">{info['chemical']}</div>
                            </div>
                            """, unsafe_allow_html=True)

                        # ── FULL BREAKDOWN EXPANDER ──
                        with st.expander("View Full Model Score Breakdown"):
                            table_rows = []
                            for i, cls in enumerate(CLASS_NAMES):
                                c_info = DISEASE_INFO.get(cls, {})
                                p_val = float(probabilities[i]) * 100.0
                                marker = " (predicted class)" if i == top_idx else ""
                                table_rows.append(f"| {c_info['category']} | {c_info['display_name']} | {p_val:.2f}%{marker} |")
                            st.markdown(
                                "| Category | Class | Model score |\n|:--|:--|--:|\n" + "\n".join(table_rows)
                            )


# ─────────────────────────────────────────────────────────────
#  HOW TO USE (Collapsible at bottom, exactly matching screenshot)
# ─────────────────────────────────────────────────────────────
st.markdown('<hr style="border:none;border-top:1px solid #30363d;margin:2rem 0 1rem 0;">', unsafe_allow_html=True)
with st.expander("How to Use This Diagnostic Tool"):
    st.markdown("""
    **1. Capture a good photograph**
    - Hold your smartphone **15–30 cm** from the leaf surface.
    - Use **natural daylight** — avoid harsh midday sun directly on the lens.
    - Photograph both the **upper surface** (adaxial) and the **lower surface** (abaxial)
      — Coffee Leaf Rust pustules appear predominantly on the underside.

    **2. Upload or capture the photo** using the panel on the left.

    **3. Stage 1 — Image Quality Gate**
    - Basic checks flag very small, extremely dark or bright, and nearly blank images.
      They do not verify that the photo contains a coffee leaf or detect blur.
    - If the photo is rejected, you will see a clear reason and a prompt to retake it.

    **4. Stage 2 — Foliar Health Classification (Healthy vs. Unhealthy)**
    - If the photo passes the quality gate, the edge classifier evaluates whether the foliage is **Healthy** (normal control) or **Unhealthy** (infected by fungal pathogens such as rust/spot or suffering necrotic stress).
    - The **model score** (e.g. 96.8%) is the model's calibrated confidence score for the predicted health status.
    - Low confidence scores are marked inconclusive. Confirm results with a clear second photo or an agricultural extension officer.

    **5. Follow the Agronomic Advisory**
    - Cultural practices (pruning, nutrition, windbreaks).
    - Chemical and biological control recommendations (KALRO / KCRI standards).

    *Disclaimer: This tool is an AI-assisted aid designed to support — not replace — the judgement of a qualified KALRO agronomist or agricultural extension officer.*
    """)


# ─────────────────────────────────────────────────────────────
#  FOOTER (Matching screenshot)
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer-text">
    Dedan Kimathi University of Technology (DeKUT) &middot; School of Engineering &middot; Department of Electrical &amp; Electronics Engineering<br>
    ETI 4210 Machine Learning Capstone Project &middot; Group 6<br>
    Beverlyne Tanui &nbsp;|&nbsp; Blair Nduta &nbsp;|&nbsp; Bruce Boge &nbsp;|&nbsp; Hezron Nyakeruma &nbsp;|&nbsp; Kilavi Musyoki
</div>
""", unsafe_allow_html=True)
