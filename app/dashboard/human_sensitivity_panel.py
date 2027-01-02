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


def build_unified_section5_guidance_html(
    interp: object,
    p_intel: object,
    res: Optional[InsulinSensitivityResult],
    target_low: float = 3.9,
    target_high: float = 10.0,
) -> str:
    """
    Synthesizes live CGM kinematics, STGNN 30m/60m forecasts, Polar activity/sleep context,
    and ISEE sensitivity state into a single punchy co-pilot cue for Section 5.
    """
    g_now = getattr(interp, "glucose_mmol", None)
    roc = getattr(interp, "roc_mmol_min", 0.0) or 0.0
    f30 = getattr(interp, "forecast_30m_p50", None)
    f60 = getattr(interp, "forecast_60m_p50", None)
    is_unrel = bool(getattr(interp, "is_unreliable_sensor", False))
    if is_unrel or g_now is None:
        return ""

    p_conn = bool(getattr(p_intel, "is_connected", False))
    steps = getattr(p_intel, "steps_today", None) if p_conn else None
    sleep_sc = getattr(p_intel, "sleep_score", None) if p_conn else None

    has_isee = bool(res is not None and res.available and res.status_code != "INSUFFICIENT_DATA")
    if not has_isee and (steps is None or steps < 12000):
        return ""

    blk = _BLOCK_WORD.get(getattr(res, "circadian_block", ""), "usual") if has_isee else "usual"
    scode = getattr(res, "status_code", "WITHIN_BASELINE") if has_isee else "WITHIN_BASELINE"
    dev = abs(float(getattr(res, "deviation_pct_vs_baseline", 0.0) or 0.0)) if has_isee else 0.0
    m_isf = getattr(res, "model_estimated_isf_mmol_per_u", None) if has_isee else None

    is_low_or_dropping_near_floor = (
        g_now < 4.6
        or (g_now < 5.8 and roc <= -0.04)
        or (f30 is not None and f30 < 4.5)
    )
    is_above_target = g_now > target_high or (f60 is not None and f60 > target_high + 1.0 and g_now > 8.5)

    cue_color = "#79c0ff"
    cue_bg = "rgba(56,139,253,0.10)"
    cue_border = "rgba(56,139,253,0.35)"

    if is_low_or_dropping_near_floor:
        cue_color = "#ffa657"
        cue_bg = "rgba(240,136,62,0.12)"
        cue_border = "rgba(240,136,62,0.40)"
        if scode == "HIGHER_SENSITIVITY" and steps and steps >= 12000:
            msg = (
                f"Insulin is pulling ~{dev:.0f}% harder than usual after {int(steps):,} steps — "
                f"keep ~10–15 g fast carbs (e.g. half a juice popper) ready if you dip toward 4.5 mmol/L."
            )
        elif scode == "HIGHER_SENSITIVITY":
            msg = (
                f"Insulin is acting ~{dev:.0f}% stronger than your {blk} baseline — "
                f"keep ~10–15 g fast carbs handy while your trend is heading down."
            )
        elif steps and steps >= 12000:
            msg = (
                f"After {int(steps):,} steps today, muscle glucose uptake can accelerate a drop — "
                f"keep ~10–15 g fast carbs handy and hold off on extra insulin."
            )
        else:
            msg = (
                "With glucose trending toward the lower boundary, hold off on any pending split dose "
                "and keep ~10–15 g fast carbs nearby."
            )
    elif is_above_target:
        if scode == "LOWER_SENSITIVITY":
            cue_color = "#fde68a"
            cue_bg = "rgba(245,158,11,0.11)"
            cue_border = "rgba(245,158,11,0.38)"
            slp_note = f" (with {int(round(sleep_sc))}/100 sleep recovery)" if (sleep_sc is not None and sleep_sc < 70) else ""
            msg = (
                f"Insulin is acting ~{dev:.0f}% slower than your {blk} baseline{slp_note} — "
                f"give active insulin extra time to clear before considering a correction."
            )
        elif scode == "HIGHER_SENSITIVITY":
            msg = (
                f"Even though glucose is elevated, sensitivity is running ~{dev:.0f}% stronger than usual — "
                f"avoid aggressive corrections while active insulin is still working."
            )
        else:
            msg = (
                f"Sensitivity matches your {blk} baseline"
                + (f" (~{m_isf:.2f} mmol/L per U)" if m_isf else "")
                + " — check active IOB and meal digestion tail before acting on this rise."
            )
    else:
        if scode == "HIGHER_SENSITIVITY":
            step_clause = f" alongside {int(steps):,} steps" if (steps and steps >= 10000) else ""
            msg = (
                f"Insulin is hitting ~{dev:.0f}% stronger than usual{step_clause} — "
                f"watch for a softer landing later and keep fast carbs nearby if you drift below 5.0 mmol/L."
            )
        elif scode == "LOWER_SENSITIVITY":
            msg = (
                f"Glucose is in range, though insulin is acting ~{dev:.0f}% slower than your {blk} pattern — "
                f"post-meal rises may take a little longer than usual to settle."
            )
        elif steps and steps >= 15000:
            msg = (
                f"Sensitivity is tracking near your {blk} baseline"
                + (f" (~{m_isf:.2f} mmol/L per U)" if m_isf else "")
                + f", though {int(steps):,} steps today can heighten late glucose uptake over the next few hours."
            )
        else:
            msg = (
                f"Sensitivity matches your {blk} baseline"
                + (f" (~{m_isf:.2f} mmol/L per U)" if m_isf else "")
                + " — steady conditions with no extra sensitivity headwinds."
            )

    return (
        f'<div style="margin:8px 0 8px 0; padding:8px 11px; border-radius:8px; '
        f'background:{cue_bg}; border:1px solid {cue_border}; font-size:0.92rem; line-height:1.42; color:#e6edf3;">'
        f'<strong style="color:{cue_color};">🧭 Twin cue:</strong> {html.escape(msg)}</div>\n'
    )
