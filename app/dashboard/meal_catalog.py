from __future__ import annotations

import base64
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st
from sqlalchemy import text

from app.database.sqlite import SessionLocal

AEST_TZ = timezone(timedelta(hours=10))
GI_SCORE_MAP = {"LOW": 1.0, "MEDIUM": 2.0, "HIGH": 3.0}


@dataclass
class SmartMealSelection:
    has_selection: bool
    total_carbs_g: Optional[float]
    blended_gi_tier: str
    is_dual_wave: bool
    meal_ids: List[int]
    canonical_summary: str


SEED_MEALS: List[Tuple[str, float, str, bool, str]] = [
    ("Porridge / Macadamia Oats (1 bowl)", 35.0, "LOW", False, "Breakfast"),
    ("Vegemite Toast (2 slices)", 30.0, "MEDIUM", False, "Breakfast"),
    ("Eggs on Sourdough Toast (2 slices)", 30.0, "LOW", False, "Breakfast"),
    ("Weet-Bix & Milk (3 biscuits)", 35.0, "MEDIUM", False, "Breakfast"),
    ("Flat White / Latte (Regular)", 10.0, "LOW", False, "Breakfast"),
    ("Chicken & Rice Bowl", 50.0, "MEDIUM", False, "Lunch"),
    ("Sandwich / Wrap (Standard)", 35.0, "MEDIUM", False, "Lunch"),
    ("Sushi Hand Rolls (2 rolls)", 45.0, "HIGH", False, "Lunch"),
    ("Meat Pie / Sausage Roll", 45.0, "MEDIUM", True, "Lunch"),
    ("Burger & Small Chips", 65.0, "HIGH", True, "Lunch"),
    ("Steak, Mash & Veg", 35.0, "MEDIUM", True, "Dinner"),
    ("Pasta Bolognese / Creamy Pasta", 60.0, "MEDIUM", True, "Dinner"),
    ("Pizza (2 slices)", 50.0, "MEDIUM", True, "Dinner"),
    ("Stir-Fry & Jasmine Rice", 55.0, "HIGH", False, "Dinner"),
    ("Fish & Chips (Regular)", 60.0, "HIGH", True, "Dinner"),
    ("Chicken Schnitzel & Chips", 55.0, "MEDIUM", True, "Dinner"),
    ("Banana / Apple (1 medium)", 20.0, "MEDIUM", False, "Snack"),
    ("Muesli / Nut Bar", 20.0, "LOW", False, "Snack"),
    ("Crackers & Cheese", 15.0, "LOW", False, "Snack"),
    ("Hypo Rescue (Juice / Jelly Beans)", 15.0, "HIGH", False, "Snack"),
]


def current_aest_meal_period(dt_utc: Optional[datetime] = None) -> str:
    now_aest = (dt_utc or datetime.now(timezone.utc)).astimezone(AEST_TZ)
    hr = now_aest.hour + (now_aest.minute / 60.0)
    if 4.0 <= hr <= 9.0:
        return "Breakfast"
    if 11.0 <= hr <= 14.0:
        return "Lunch"
    if 17.0 <= hr <= 20.0:
        return "Dinner"
    return "Snack"


def _infer_default_category(name: str, meal_period: str) -> str:
    n_low = name.lower()
    if " + " in name or "combo" in n_low:
        return "Combos"
    if any(k in n_low for k in ("flat white", "latte", "coffee", "juice", "hypo rescue", "tea", "milk", "smoothie", "drink")):
        return "Drinks & Rescue"
    return meal_period if meal_period in ("Breakfast", "Lunch", "Dinner", "Snack") else "Snack"


def ensure_meal_catalog_table() -> None:
    with SessionLocal() as db:
        db.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS meal_catalog (
                    id SERIAL PRIMARY KEY,
                    name VARCHAR(120) UNIQUE NOT NULL,
                    carbs_g DOUBLE PRECISION NOT NULL,
                    gi_tier VARCHAR(16) NOT NULL DEFAULT 'MEDIUM',
                    is_dual_wave BOOLEAN NOT NULL DEFAULT FALSE,
                    meal_period VARCHAR(24) NOT NULL DEFAULT 'Snack',
                    category VARCHAR(32) NOT NULL DEFAULT 'Snack',
                    usage_count INTEGER NOT NULL DEFAULT 0,
                    last_used_utc TIMESTAMP NULL,
                    created_utc TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
        )
        # Safe online migration for existing tables created before `category` column existed
        db.execute(text("ALTER TABLE meal_catalog ADD COLUMN IF NOT EXISTS category VARCHAR(32) NOT NULL DEFAULT 'Snack'"))

        cnt = db.execute(text("SELECT COUNT(*) FROM meal_catalog")).scalar() or 0
        if cnt == 0:
            for name, carbs_g, gi_tier, is_dual, period in SEED_MEALS:
                cat = _infer_default_category(name, period)
                db.execute(
                    text(
                        """
                        INSERT INTO meal_catalog (name, carbs_g, gi_tier, is_dual_wave, meal_period, category)
                        VALUES (:n, :c, :g, :d, :p, :cat)
                        ON CONFLICT (name) DO NOTHING
                        """
                    ),
                    {"n": name, "c": carbs_g, "g": gi_tier, "d": is_dual, "p": period, "cat": cat},
                )
        else:
            # Backfill Drinks & Combos on existing seeded rows where category still equals generic default
            rows = db.execute(text("SELECT id, name, meal_period, category FROM meal_catalog")).mappings().all()
            for r in rows:
                inferred = _infer_default_category(r["name"], r["meal_period"])
                if r["category"] == "Snack" and inferred != "Snack":
                    db.execute(
                        text("UPDATE meal_catalog SET category = :cat WHERE id = :id"),
                        {"cat": inferred, "id": r["id"]},
                    )
        db.commit()


def fetch_sorted_meal_catalog(active_period: Optional[str] = None) -> List[Dict[str, Any]]:
    ensure_meal_catalog_table()
    period = active_period or current_aest_meal_period()
    with SessionLocal() as db:
        rows = db.execute(
            text(
                """
                SELECT id, name, carbs_g, gi_tier, is_dual_wave, meal_period, category, usage_count
                FROM meal_catalog
                ORDER BY
                    CASE WHEN meal_period = :p THEN 0 ELSE 1 END ASC,
                    usage_count DESC,
                    name ASC
                """
            ),
            {"p": period},
        ).mappings().all()
    return [dict(r) for r in rows]


def upsert_meal_in_catalog(
    name: str,
    carbs_g: float,
    gi_tier: str = "MEDIUM",
    is_dual_wave: bool = False,
    meal_period: str = "Snack",
    category: Optional[str] = None,
) -> None:
    clean_name = " ".join(name.strip().split())
    if not clean_name:
        return
    gi_norm = gi_tier.upper() if gi_tier.upper() in ("LOW", "MEDIUM", "HIGH") else "MEDIUM"
    rounded_carbs = float(max(5.0, round(float(carbs_g) / 5.0) * 5.0))
    cat_final = category or _infer_default_category(clean_name, meal_period)
    ensure_meal_catalog_table()
    with SessionLocal() as db:
        db.execute(
            text(
                """
                INSERT INTO meal_catalog (name, carbs_g, gi_tier, is_dual_wave, meal_period, category, usage_count, last_used_utc)
                VALUES (:n, :c, :g, :d, :p, :cat, 1, CURRENT_TIMESTAMP)
                ON CONFLICT (name) DO UPDATE SET
                    carbs_g = EXCLUDED.carbs_g,
                    gi_tier = EXCLUDED.gi_tier,
                    is_dual_wave = EXCLUDED.is_dual_wave,
                    meal_period = EXCLUDED.meal_period,
                    category = EXCLUDED.category,
                    usage_count = meal_catalog.usage_count + 1,
                    last_used_utc = CURRENT_TIMESTAMP
                """
            ),
            {
                "n": clean_name[:120],
                "c": rounded_carbs,
                "g": gi_norm,
                "d": bool(is_dual_wave),
                "p": meal_period,
                "cat": cat_final,
            },
        )
        db.commit()


def increment_meal_usage(meal_ids: List[int]) -> None:
    if not meal_ids:
        return
    ensure_meal_catalog_table()
    with SessionLocal() as db:
        for mid in meal_ids:
            db.execute(
                text("UPDATE meal_catalog SET usage_count = usage_count + 1, last_used_utc = CURRENT_TIMESTAMP WHERE id = :mid"),
                {"mid": int(mid)},
            )
        db.commit()

def _blend_gi_tiers(items_with_carbs: List[Tuple[str, float]]) -> str:
    tot_c = sum(c for _, c in items_with_carbs)
    if tot_c <= 0:
        return "MEDIUM"
    weighted = sum(GI_SCORE_MAP.get(gi.upper(), 2.0) * c for gi, c in items_with_carbs) / tot_c
    return "LOW" if weighted < 1.55 else ("HIGH" if weighted > 2.45 else "MEDIUM")


def _log_photo_ai(msg: str) -> None:
    ts = datetime.now(timezone.utc).astimezone(AEST_TZ).strftime("%Y-%m-%d %H:%M:%S AEST")
    line = f"{ts} | PHOTO_AI | {msg}"
    print(line, file=sys.stderr, flush=True)
    try:
        if "sb_photo_ai_logs" not in st.session_state:
            st.session_state["sb_photo_ai_logs"] = []
        st.session_state["sb_photo_ai_logs"].append(line)
        st.session_state["sb_photo_ai_logs"] = st.session_state["sb_photo_ai_logs"][-20:]
    except Exception:
        pass
    for lp in (Path("/app/data/exports/photo_ai.log"), Path("/tmp/photo_ai.log")):
        try:
            lp.parent.mkdir(parents=True, exist_ok=True)
            with lp.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except Exception:
            pass


def _compress_image_for_vision(image_bytes: bytes, mime_type: str = "image/jpeg", max_side: int = 768) -> Tuple[bytes, str]:
    """Downscales large camera photos to <=768px JPEG (typically ~55-110KB) to avoid gateway timeouts."""
    try:
        from PIL import Image, ImageOps
        with Image.open(io.BytesIO(image_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            w, h = img.size
            if max(w, h) > max_side:
                scale = max_side / float(max(w, h))
                img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=78, optimize=True)
            comp = buf.getvalue()
            _log_photo_ai(f"COMPRESS | orig={len(image_bytes)}B ({w}x{h}) -> jpeg={len(comp)}B ({img.size[0]}x{img.size[1]})")
            return comp, "image/jpeg"
    except Exception as exc:
        _log_photo_ai(f"COMPRESS_SKIP | Using raw bytes ({len(image_bytes)}B); reason={exc}")
        return image_bytes, mime_type


def _extract_json_dict(raw_text: str) -> Dict[str, Any]:
    """Extracts JSON object cleanly even if wrapped in markdown fences or <think> tags."""
    cleaned = (raw_text or "").strip()
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.S | re.I).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def estimate_meal_from_photo(image_bytes: bytes, mime_type: str = "image/jpeg") -> Dict[str, Any]:
    t0 = time.perf_counter()
    period = current_aest_meal_period()

    groq_key = (os.getenv("GROQ_API_KEY") or "").strip()
    openrouter_key = (os.getenv("OPENROUTER_API_KEY") or "").strip()

    comp_bytes, comp_mime = _compress_image_for_vision(image_bytes, mime_type=mime_type, max_side=768)
    b64_img = base64.b64encode(comp_bytes).decode("ascii")

    prompt = (
        "Estimate total digestible carbohydrates for a Type 1 Diabetes meal log from this food photo. "
        "Do NOT over-think; reply immediately with ONLY a valid JSON object (no markdown) using exact keys: "
        "canonical_name (2-5 word reusable meal title), "
        "carbs_g (number rounded to nearest 5), "
        "gi_tier ('LOW', 'MEDIUM', or 'HIGH'), "
        "is_dual_wave (boolean, true when high fat/protein delays digestion), "
        "confidence ('HIGH', 'MEDIUM', or 'LOW'), "
        "item_breakdown (brief per-item carb string)."
    )

    def _finalize(parsed: Dict[str, Any], provider: str) -> Dict[str, Any]:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        _log_photo_ai(f"SUCCESS | provider={provider} | total_latency={dt_ms:.0f}ms | parsed={json.dumps(parsed)}")
        gi_est = str(parsed.get("gi_tier", "MEDIUM")).upper()
        return {
            "status": "ok",
            "canonical_name": str(parsed.get("canonical_name", f"{period} Meal")).strip()[:120],
            "carbs_g": float(max(5.0, round(float(parsed.get("carbs_g", 30.0)) / 5.0) * 5.0)),
            "gi_tier": gi_est if gi_est in ("LOW", "MEDIUM", "HIGH") else "MEDIUM",
            "is_dual_wave": bool(parsed.get("is_dual_wave", False)),
            "meal_period": period,
            "confidence": str(parsed.get("confidence", "MEDIUM")).upper(),
            "item_breakdown": str(parsed.get("item_breakdown", "")),
        }

    errors_seen: List[str] = []

    # Priority 1: Groq LPU Free Vision (fast dedicated inference when GROQ_API_KEY is present)
    if groq_key:
        groq_candidates = ["qwen/qwen3.8-27b"]
        cfg_g = (os.getenv("GROQ_VISION_MODEL") or "").strip()
        if cfg_g and cfg_g not in groq_candidates and "llama-4-scout" not in cfg_g:
            groq_candidates.insert(0, cfg_g)

        for g_model in groq_candidates:
            t_try = time.perf_counter()
            _log_photo_ai(f"TRY_GROQ | model={g_model} | payload_b64={len(b64_img)}B")
            payload = {
                "model": g_model,
                "response_format": {"type": "json_object"},
                "temperature": 0.1,
                "max_completion_tokens": 450,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:{comp_mime};base64,{b64_img}"}},
                        ],
                    }
                ],
            }
            req = urllib.request.Request(
                "https://api.groq.com/openai/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {groq_key}",
                    "User-Agent": "PhysionDashboard/4.1",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=20) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                content = raw["choices"][0]["message"].get("content") or ""
                return _finalize(_extract_json_dict(str(content)), f"GROQ({g_model})")
            except urllib.error.HTTPError as he:
                b_snip = he.read().decode("utf-8", errors="replace")[:240]
                dt_try = (time.perf_counter() - t_try) * 1000.0
                errors_seen.append(f"Groq {g_model}: HTTP {he.code}")
                _log_photo_ai(f"GROQ_FAIL | model={g_model} | {dt_try:.0f}ms | HTTP {he.code} | body={b_snip}")
            except Exception as exc:
                errors_seen.append(f"Groq {g_model}: {type(exc).__name__}")
                _log_photo_ai(f"GROQ_FAIL | model={g_model} | {exc}")

    # Priority 2: OpenRouter Multi-Provider Free Vision Rotation
    if openrouter_key:
        candidates = [
            "google/gemma-4-26b-a4b-it:free",
            "particle-ai/particle-1:free",
            "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
            "nvidia/nemotron-3.5-super-vl:free",
            "openrouter/free",
        ]
        for idx, m_slug in enumerate(candidates, start=1):
            t_try = time.perf_counter()
            _log_photo_ai(f"TRY_OR {idx}/{len(candidates)} | model={m_slug} | payload_b64={len(b64_img)}B")
            payload = {
                "model": m_slug,
                "temperature": 0.1,
                "max_tokens": 450,
                "reasoning": {"effort": "low"},
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:{comp_mime};base64,{b64_img}"}},
                        ],
                    }
                ],
            }
            req = urllib.request.Request(
                "https://openrouter.ai/api/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {openrouter_key}",
                    "HTTP-Referer": "https://physion.local",
                    "X-Title": "Physion T1D Companion",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=25) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                used_model = raw.get("model", m_slug)
                msg_obj = raw["choices"][0]["message"]
                content = msg_obj.get("content") or ""
                if isinstance(content, list):
                    content = " ".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
                return _finalize(_extract_json_dict(str(content)), f"OPENROUTER({used_model})")
            except urllib.error.HTTPError as he:
                b_snip = ""
                try:
                    b_snip = he.read().decode("utf-8", errors="replace")[:260]
                except Exception:
                    pass
                dt_try = (time.perf_counter() - t_try) * 1000.0
                errors_seen.append(f"{m_slug}: HTTP {he.code}")
                _log_photo_ai(f"OR_FAIL {idx}/{len(candidates)} | model={m_slug} | {dt_try:.0f}ms | HTTP {he.code} | body={b_snip}")
                if he.code in (401, 403):
                    break
                if he.code == 429:
                    time.sleep(0.8)
            except Exception as exc:
                dt_try = (time.perf_counter() - t_try) * 1000.0
                errors_seen.append(f"{m_slug}: {type(exc).__name__}")
                _log_photo_ai(f"OR_FAIL {idx}/{len(candidates)} | model={m_slug} | {dt_try:.0f}ms | {exc}")

    if errors_seen:
        return {
            "status": "error",
            "message": f"Free vision endpoints congested ({' · '.join(errors_seen[-3:])}). Expand 'View Photo AI Log Trace' below for details.",
            "canonical_name": f"{period} Meal",
            "carbs_g": 30.0,
            "gi_tier": "MEDIUM",
            "is_dual_wave": False,
            "meal_period": period,
            "confidence": "LOW",
            "item_breakdown": "",
        }

    _log_photo_ai("SKIP_API | PLACEHOLDER_MODE")
    return {
        "status": "placeholder",
        "message": "Photo AI is in Placeholder Mode. Add GROQ_API_KEY or OPENROUTER_API_KEY to activate free vision.",
        "canonical_name": f"{period} Photo Meal",
        "carbs_g": 35.0,
        "gi_tier": "MEDIUM",
        "is_dual_wave": False,
        "meal_period": period,
        "confidence": "PLACEHOLDER",
        "item_breakdown": "Placeholder preview — adjust slider below to save to your library.",
    }


def render_smart_meal_selector_sidebar() -> SmartMealSelection:
    active_p = current_aest_meal_period()
    catalog = fetch_sorted_meal_catalog(active_period=active_p)

    by_id: Dict[int, Dict[str, Any]] = {}
    label_by_id: Dict[int, str] = {}
    id_by_label: Dict[str, int] = {}

    for item in catalog:
        mid = int(item["id"])
        dual_icon = " 🍕" if item["is_dual_wave"] else ""
        stars = f" · ★{item['usage_count']}" if item["usage_count"] > 0 else ""
        lbl = f"{item['name']} ({int(item['carbs_g'])}g · {item['gi_tier'][0]}-GI{dual_icon}){stars}"
        by_id[mid] = item
        label_by_id[mid] = lbl
        id_by_label[lbl] = mid

    # Group tabs — default automatically to current AEST meal window
    group_defs = [
        ("🌅 Breakfast", "Breakfast"),
        ("🥪 Lunch", "Lunch"),
        ("🍽️ Dinner", "Dinner"),
        ("🍎 Snacks", "Snack"),
        ("☕ Drinks", "Drinks & Rescue"),
        ("🔗 Combos", "Combos"),
        ("⭐ Top Picks", "FAV"),
        ("📋 All", "ALL"),
    ]
    group_labels = [g[0] for g in group_defs]
    group_map = dict(group_defs)
    default_idx = next((i for i, (_, code) in enumerate(group_defs) if code == active_p), 0)

    with st.expander("📷 Snap / Upload Meal Photo (AI Carbs)", expanded=False):
        use_cam = st.toggle("Use device camera", value=False, key="sb_use_camera_toggle")
        photo = (
            st.camera_input("Take a photo of your plate", key="sb_meal_cam")
            if use_cam
            else st.file_uploader("Upload or snap meal photo", type=["jpg", "jpeg", "png", "webp"], key="sb_meal_file")
        )
        if photo is not None:
            if not use_cam:
                st.image(photo, width="stretch")
            if st.button("🤖 Derive Carbs from Photo", width="stretch", key="sb_btn_est_photo"):
                st.session_state["sb_photo_est"] = estimate_meal_from_photo(
                    photo.getvalue(), mime_type=getattr(photo, "type", None) or "image/jpeg"
                )
        est = st.session_state.get("sb_photo_est")
        if est:
            if est.get("status") == "placeholder":
                st.info(est["message"])
            elif est.get("status") == "error":
                st.warning(est["message"])
            else:
                st.success(
                    f"**{est['canonical_name']}** · ~**{est['carbs_g']:.0f} g** "
                    f"({est['gi_tier']} GI{' · 🍕 Dual-Wave' if est['is_dual_wave'] else ''}) · Conf: {est['confidence']}"
                )
                if est.get("item_breakdown"):
                    st.caption(est["item_breakdown"])
            p_name = st.text_input("Library meal name", value=str(est.get("canonical_name", "")), key="sb_ph_name")
            cat_opts = ["Breakfast", "Lunch", "Dinner", "Snack", "Drinks & Rescue", "Combos"]
            def_cat = est.get("meal_period", active_p)
            p_cat = st.selectbox("Save under group", cat_opts, index=cat_opts.index(def_cat) if def_cat in cat_opts else 3, key="sb_ph_cat")
            p_carbs = st.select_slider(
                "Derived carbs (g)",
                options=list(range(5, 185, 5)),
                value=int(min(180, max(5, round(float(est.get("carbs_g", 35.0)) / 5.0) * 5))),
                key="sb_ph_carbs",
            )
            if st.button("➕ Save Photo Meal to My Library", width="stretch", key="sb_save_photo_meal") and p_name.strip():
                period_for_cat = p_cat if p_cat in ("Breakfast", "Lunch", "Dinner", "Snack") else active_p
                upsert_meal_in_catalog(
                    p_name,
                    float(p_carbs),
                    str(est.get("gi_tier", "MEDIUM")),
                    bool(est.get("is_dual_wave", False)),
                    period_for_cat,
                    category=p_cat,
                )
                st.session_state.pop("sb_photo_est", None)
                st.rerun()

        if st.session_state.get("sb_photo_ai_logs"):
            with st.expander("🔍 View Photo AI Log Trace", expanded=False):
                st.code("\n".join(st.session_state["sb_photo_ai_logs"][-10:]), language="text")

    with st.expander("➕ Teach Library a New Regular Meal", expanded=False):
        n_name = st.text_input("Canonical meal title", placeholder="e.g. Brookfarm Macadamia Porridge", key="sb_new_m_name")
        cat_opts = ["Breakfast", "Lunch", "Dinner", "Snack", "Drinks & Rescue", "Combos"]
        n_cat = st.selectbox("Meal group", cat_opts, index=cat_opts.index(active_p) if active_p in cat_opts else 3, key="sb_new_m_cat")
        n_carbs = st.select_slider("Standard serve carbs (g)", options=list(range(5, 185, 5)), value=35, key="sb_new_m_carbs")
        n_gi = st.selectbox("Digestion speed (GI)", ["LOW", "MEDIUM", "HIGH"], index=1, key="sb_new_m_gi")
        n_dual = st.checkbox("High fat/protein (Dual-Wave delayed tail)", value=False, key="sb_new_m_dual")
        if st.button("💾 Save to Meal Library", width="stretch", key="sb_btn_save_lib") and n_name.strip():
            period_for_cat = n_cat if n_cat in ("Breakfast", "Lunch", "Dinner", "Snack") else active_p
            upsert_meal_in_catalog(n_name, float(n_carbs), n_gi, n_dual, period_for_cat, category=n_cat)
            st.success(f"Added '{n_name.strip()}' ({n_carbs}g) to {n_cat}!")
            st.rerun()

    st.caption(f"🍽️ **Quick Meal Library** *(active window: {active_p})*")
    chosen_grp_lbl = st.selectbox(
        "1️⃣ Filter Meal Group",
        options=group_labels,
        index=default_idx,
        key="sb_meal_group_filter",
    )
    grp_code = group_map[chosen_grp_lbl]

    # Keep previously picked items visible in options even when switching group tabs to add a drink/side!
    prev_picked_labels: List[str] = [
        lbl for lbl in st.session_state.get("sb_smart_meal_picks", []) if lbl in id_by_label
    ]

    filtered_labels: List[str] = []
    for item in catalog:
        mid = int(item["id"])
        lbl = label_by_id[mid]
        cat = item.get("category") or item.get("meal_period", "Snack")
        include = (
            grp_code == "ALL"
            or (grp_code == "FAV" and int(item.get("usage_count", 0)) > 0)
            or (grp_code == cat)
            or (grp_code in ("Breakfast", "Lunch", "Dinner", "Snack") and item.get("meal_period") == grp_code and cat != "Drinks & Rescue")
        )
        if include or lbl in prev_picked_labels:
            filtered_labels.append(lbl)

    # Fallback to All if a group (e.g. Combos or Top Picks) has 0 items yet
    if not filtered_labels:
        st.caption("*(No items in this group yet — showing all meals)*")
        filtered_labels = list(id_by_label.keys())

    picked = st.multiselect(
        f"2️⃣ Select from {chosen_grp_lbl} ({len(filtered_labels)} items)",
        options=filtered_labels,
        default=prev_picked_labels,
        key="sb_smart_meal_picks",
    )

    portion_options = {
        "0.5× (Half serve)": 0.5,
        "0.75× (Light serve)": 0.75,
        "1.0× (Standard serve)": 1.0,
        "1.25× (Generous serve)": 1.25,
        "1.5× (Large serve)": 1.5,
        "2.0× (Double serve)": 2.0,
    }
    portion_lbl = st.selectbox("3️⃣ Portion multiplier", list(portion_options.keys()), index=2, key="sb_smart_portion")
    mult = portion_options[portion_lbl]

    selection = SmartMealSelection(False, None, "MEDIUM", False, [], "")
    if picked:
        total_c = 0.0
        gi_pairs: List[Tuple[str, float]] = []
        any_dual = False
        m_ids: List[int] = []
        names: List[str] = []
        for lbl in picked:
            it = by_id[id_by_label[lbl]]
            item_c = float(it["carbs_g"]) * mult
            total_c += item_c
            gi_pairs.append((str(it["gi_tier"]), item_c))
            any_dual = any_dual or bool(it["is_dual_wave"])
            m_ids.append(int(it["id"]))
            names.append(str(it["name"]))
        rounded_total = float(round(total_c))
        blended_gi = _blend_gi_tiers(gi_pairs)
        combo_title = " + ".join(names)
        selection = SmartMealSelection(True, rounded_total, blended_gi, any_dual, m_ids, combo_title)
        st.success(f"**{rounded_total:.0f} g carbs** · **{blended_gi} GI**{' · 🍕 Dual-Wave' if any_dual else ''}")

        # 1-Tap "Save as Reusable Combo" whenever 2+ items are combined
        if len(picked) >= 2:
            if st.button("🔗 Save Picked Items as 1-Tap Combo", width="stretch", key="sb_save_combo_btn"):
                short_combo = ("Combo: " + combo_title)[:118]
                upsert_meal_in_catalog(
                    name=short_combo,
                    carbs_g=rounded_total,
                    gi_tier=blended_gi,
                    is_dual_wave=any_dual,
                    meal_period=active_p,
                    category="Combos",
                )
                st.toast(f"Saved '{short_combo}' ({rounded_total:.0f}g) under 🔗 Combos!")
                st.rerun()

    return selection
