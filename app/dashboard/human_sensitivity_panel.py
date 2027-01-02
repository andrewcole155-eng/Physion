"""
Human-centred Section 6 renderer for Console 1 'Your health snapshot'.
"""
from __future__ import annotations

import html
import re
from typing import Optional
import streamlit as st

from app.ml.insulin_sensitivity import InsulinSensitivityResult

_BLOCK_WORD = {
    "OVERNIGHT": "overnight",
    "DAWN_MORNING": "morning",
    "DAYTIME": "daytime",
    "EVENING": "evening",
}

_TREND_SHORT = {
    "Improving": "↗ Improving",
    "Stable": "→ Stable",
    "Declining": "↘ Declining",
}


def _compact_factor_chip(factor_key: str, summary: str, label: str) -> str:
    if factor_key == "PKPD_ACTIVE_BALANCE":
        m = re.search(r"([\d.]+)\s*U active.*?([\d.]+)\s*g", summary)
        if m:
            return f"{m.group(1)} U IOB & {m.group(2)}g carbs"
        return "Active IOB & carbs"
    if factor_key == "SUSTAINED_HYPERGLYCEMIA":
        m = re.search(r"(\d+%)\s+of the last 6 hours", summary)
        return f"{m.group(1)} >10 mmol/L (6h)" if m else "Recent high glucose"
    if factor_key == "POLAR_ACTIVITY_LOAD":
        m = re.search(r"logged\s+([\d,]+)\s+steps", summary)
        return f"{m.group(1)} steps" if m else "Recent activity"
    if factor_key == "POLAR_SLEEP_RECOVERY":
        m = re.search(r"Sleep score\s+(\d+/100)", summary)
        return f"Sleep {m.group(1)}" if m else "Sleep recovery"
    if factor_key == "POLAR_AUTONOMIC_HRV":
        m = re.search(r"RMSSD\s+(\d+\s*ms)", summary)
        return f"HRV {m.group(1)}" if m else "HRV context"
    return label


def build_snapshot_section6_html(res: Optional[InsulinSensitivityResult]) -> str:
    """Builds zero-indent HTML for Section 6 inside `hc-snapshot-card`."""
    if res is None:
        return ""

    clin = f"{res.clinical_isf_mmol_per_u:.2f}"
    if not res.available or res.status_code == "INSUFFICIENT_DATA":
        return (
            f'<div class="hc-snap-sec">\n'
            f'<div class="hc-snap-num">6. YOUR INSULIN SENSITIVITY</div>\n'
            f'<div style="margin-bottom:8px;"><span class="hc-snap-pill hc-pill-neutral">Building baseline</span></div>\n'
            f'<div class="hc-snap-body">Need a bit more clean sensor and logged insulin history to estimate today\'s response.</div>\n'
            f'<div class="hc-snap-footnote">Configured setting ({clin} mmol/L per U) unchanged.</div>\n'
            f'</div>\n'
        )

    blk = _BLOCK_WORD.get(res.circadian_block, "usual")
    m_isf = res.model_estimated_isf_mmol_per_u or res.clinical_isf_mmol_per_u
    b_isf = res.baseline_isf_mmol_per_u or res.clinical_isf_mmol_per_u
    dev = res.deviation_pct_vs_baseline or 0.0

    if res.status_code == "LOWER_SENSITIVITY":
        pill_cls = "hc-pill-orange"
        pill_txt = f"Weaker effect ({dev:+.0f}%)"
        lead = f"1 U is lowering glucose by ~{m_isf:.2f} mmol/L — about {abs(dev):.0f}% less drop than your usual {blk} response ({b_isf:.2f})."
    elif res.status_code == "HIGHER_SENSITIVITY":
        pill_cls = "hc-pill-amber"
        pill_txt = f"Stronger effect ({dev:+.0f}%)"
        lead = f"1 U is lowering glucose by ~{m_isf:.2f} mmol/L — about {abs(dev):.0f}% stronger than your usual {blk} response ({b_isf:.2f})."
    else:
        pill_cls = "hc-pill-green"
        pill_txt = "Usual response"
        lead = f"1 U is lowering glucose by ~{m_isf:.2f} mmol/L — matching your usual {blk} response ({b_isf:.2f})."

    dur_tag = ""
    if res.shift_persistence == "PERSISTENT_DEVIATION":
        dur_tag = " · Multi-day trend"
    elif res.shift_persistence == "TEMPORARY_SHIFT":
        dur_tag = " · Short-term shift"

    trend_txt = _TREND_SHORT.get(res.trend_direction, res.trend_direction)
    right_meta = html.escape(f"Trend: {trend_txt} · {res.confidence_tier} confidence{dur_tag}")

    chips = [
        _compact_factor_chip(f.factor_key, f.observed_summary, f.label)
        for f in (res.contributing_factors or [])[:4]
    ]
    chips_line = (
        f'<div class="hc-snap-body" style="color:#b1bac4; font-size:0.90rem; margin-top:4px;">'
        f'Factored in: {html.escape(" · ".join(chips))}</div>\n'
        if chips
        else ""
    )

    return (
        f'<div class="hc-snap-sec">\n'
        f'<div class="hc-snap-num">6. YOUR INSULIN SENSITIVITY</div>\n'
        f'<div class="hc-snap-row-between" style="margin-bottom:8px; gap:8px;">\n'
        f'<span class="hc-snap-pill {pill_cls}">{html.escape(pill_txt)}</span>\n'
        f'<span style="font-size:0.86rem; color:#c9d1d9;">{right_meta}</span>\n'
        f'</div>\n'
        f'<div class="hc-snap-body">{html.escape(lead)}</div>\n'
        f'{chips_line}'
        f'<div class="hc-snap-footnote">Observational context · Configured {clin} mmol/L/U setting unchanged.</div>\n'
        f'</div>\n'
    )


def render_sensitivity_details_expander(res: Optional[InsulinSensitivityResult]) -> None:
    if res is None or not res.available:
        return
    with st.expander("🔬 Insulin sensitivity breakdown (Configured vs Observed vs Twin)", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Configured ISF", f"{res.clinical_isf_mmol_per_u:.2f} mmol/L/U", "Bolus setting")
        c2.metric(
            "Observed (8h)",
            f"{res.observed_isf_8h_mmol_per_u:.2f} mmol/L/U" if res.observed_isf_8h_mmol_per_u else "—",
            f"24h: {res.observed_isf_24h_mmol_per_u:.2f}" if res.observed_isf_24h_mmol_per_u else "No 24h window",
        )
        c3.metric(
            "Digital Twin",
            f"{res.model_estimated_isf_mmol_per_u:.2f} mmol/L/U" if res.model_estimated_isf_mmol_per_u else "—",
            f"{res.deviation_pct_vs_baseline:+.0f}% vs baseline" if res.deviation_pct_vs_baseline is not None else "—",
        )
        c4.metric(
            "Clean Corrections (7d)",
            f"{res.episodic_correction_isf_mmol_per_u:.2f} mmol/L/U" if res.episodic_correction_isf_mmol_per_u else "None isolated",
            f"n = {res.episodic_correction_count_7d} boluses",
        )


def render_insulin_sensitivity_overview_card(res: InsulinSensitivityResult) -> None:
    """Backwards-compatible no-op wrapper: state is rendered in Section 6 of Health Snapshot."""
    st.session_state["_c1_isee_result"] = res
