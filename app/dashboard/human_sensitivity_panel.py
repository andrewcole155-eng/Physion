"""
Human-centred Console 1 overview presentation for Physion Insulin Sensitivity (ISEE).
Accessible, non-causal plain-language card matching human_console.py dark styling.
"""
from __future__ import annotations

import html
import streamlit as st

from app.ml.insulin_sensitivity import InsulinSensitivityResult, UNAVAILABLE_MSG


_PALETTE = {
    "WITHIN_BASELINE": ("#10b981", "rgba(16,185,129,0.10)", "rgba(16,185,129,0.38)", "#a7f3d0"),
    "HIGHER_SENSITIVITY": ("#38bdf8", "rgba(56,189,248,0.11)", "rgba(56,189,248,0.42)", "#bae6fd"),
    "LOWER_SENSITIVITY": ("#f59e0b", "rgba(245,158,11,0.11)", "rgba(245,158,11,0.42)", "#fde68a"),
    "INSUFFICIENT_DATA": ("#94a3b8", "rgba(148,163,184,0.10)", "rgba(148,163,184,0.32)", "#cbd5e1"),
}

_TREND_GLYPH = {
    "Improving": "↗ Improving",
    "Stable": "→ Stable",
    "Declining": "↘ Declining",
    "Unavailable": "—",
}


def render_insulin_sensitivity_overview_card(res: InsulinSensitivityResult) -> None:
    """Renders the human-centred Insulin Sensitivity card on Console 1."""
    border_hex, bg_rgba, outline_rgba, accent_txt = _PALETTE.get(
        res.status_code, _PALETTE["INSUFFICIENT_DATA"]
    )

    if not res.available or res.status_code == "INSUFFICIENT_DATA":
        st.markdown(
            f"""
            <div style="padding:14px 18px;border-radius:12px;margin:10px 0 14px 0;
                        background:{bg_rgba};border:1px solid {outline_rgba};
                        border-left:4px solid {border_hex};color:#e2e8f0;">
              <div style="font-size:0.74rem;letter-spacing:0.07em;text-transform:uppercase;color:#94a3b8;font-weight:700;">
                INSULIN SENSITIVITY · DIGITAL TWIN CONTEXT
              </div>
              <div style="font-size:1.02rem;font-weight:600;margin-top:4px;color:{accent_txt};">
                {html.escape(UNAVAILABLE_MSG)}
              </div>
              <div style="font-size:0.83rem;color:#94a3b8;margin-top:4px;">
                Physion waits for sufficient non-simulated CGM readings and logged insulin history before estimating responsiveness.
                Configured reference ISF remains {res.clinical_isf_mmol_per_u:.2f} mmol/L per U.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    persistence_badge = (
        "Persistent multi-day pattern"
        if res.shift_persistence == "PERSISTENT_DEVIATION"
        else ("Temporary short-term shift" if res.shift_persistence == "TEMPORARY_SHIFT" else "Normal daily fluctuation")
    )
    trend_str = _TREND_GLYPH.get(res.trend_direction, res.trend_direction)

    factors_html = ""
    if res.contributing_factors:
        items = "".join(
            f"<li style='margin:3px 0;'><strong>{html.escape(f.label)}:</strong> "
            f"{html.escape(f.observed_summary)}</li>"
            for f in res.contributing_factors[:4]
        )
        factors_html = (
            f"<div style='margin-top:8px;font-size:0.85rem;color:#cbd5e1;'>"
            f"<strong>Contributing observations (associative context):</strong>"
            f"<ul style='margin:4px 0 2px 18px;padding:0;'>{items}</ul></div>"
        )

    base_line = (
        f"{res.baseline_isf_mmol_per_u:.2f} mmol/L per U across {res.circadian_label} "
        f"(established from {max(1, res.baseline_sample_days)}d history · configured clinical ref: {res.clinical_isf_mmol_per_u:.2f} mmol/L per U)"
    )

    st.markdown(
        f"""
        <div style="padding:15px 18px;border-radius:12px;margin:10px 0 14px 0;
                    background:{bg_rgba};border:1px solid {outline_rgba};
                    border-left:4px solid {border_hex};color:#f1f5f9;">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
            <span style="font-size:0.74rem;letter-spacing:0.07em;text-transform:uppercase;color:#cbd5e1;font-weight:700;">
              INSULIN SENSITIVITY · {html.escape(persistence_badge.upper())}
            </span>
            <span style="font-size:0.80rem;color:{accent_txt};font-weight:600;">
              Confidence: {html.escape(res.confidence_tier)} &nbsp;·&nbsp; Trend: {html.escape(trend_str)}
            </span>
          </div>
          <div style="font-size:1.12rem;font-weight:700;color:{accent_txt};margin-top:4px;">
            {html.escape(res.state_headline)}
          </div>
          <div style="font-size:0.91rem;line-height:1.45;color:#e2e8f0;margin-top:6px;">
            {html.escape(res.plain_language_summary)}
          </div>
          <div style="margin-top:9px;padding-top:8px;border-top:1px solid rgba(148,163,184,0.18);font-size:0.85rem;color:#cbd5e1;">
            <div><strong>Personal baseline:</strong> {html.escape(base_line)}</div>
            <div style="margin-top:3px;"><strong>Current observation:</strong> {html.escape(res.what_changed_line)}</div>
          </div>
          {factors_html}
          <div style="margin-top:8px;font-size:0.76rem;color:#94a3b8;">
            Observational digital-twin estimate only — separate from your clinically configured bolus calculator settings.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("🔬 View three-tier sensitivity breakdown (Configured vs Observed vs Model)", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("1. Configured ISF", f"{res.clinical_isf_mmol_per_u:.2f} mmol/L/U", "Clinical reference")
        c2.metric(
            "2. Observed (8h PK/PD)",
            f"{res.observed_isf_8h_mmol_per_u:.2f} mmol/L/U" if res.observed_isf_8h_mmol_per_u else "—",
            f"24h: {res.observed_isf_24h_mmol_per_u:.2f}" if res.observed_isf_24h_mmol_per_u else "No 24h window",
        )
        c3.metric(
            "3. Digital Twin Estimate",
            f"{res.model_estimated_isf_mmol_per_u:.2f} mmol/L/U" if res.model_estimated_isf_mmol_per_u else "—",
            f"{res.deviation_pct_vs_baseline:+.0f}% vs baseline" if res.deviation_pct_vs_baseline is not None else "—",
        )
        c4.metric(
            "Clean Corrections (7d)",
            f"{res.episodic_correction_isf_mmol_per_u:.2f} mmol/L/U" if res.episodic_correction_isf_mmol_per_u else "None isolated",
            f"n = {res.episodic_correction_count_7d} isolated boluses",
        )