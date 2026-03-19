# -*- coding: utf-8 -*-
"""
Streamlit Frontend for SPECTRE Sortie Simulation
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import numpy as np
import calendar
from calendar import month_name
import datetime
import math
import re
from datetime import date, datetime
from pandas.tseries.holiday import USFederalHolidayCalendar
from scipy import stats
from sim_engine import run_weekly_simulation, run_personnel_simulation, run_historical_simulation
from io import BytesIO
from PIL import Image
# RIM / North Star projection engine
from simulations.rim_projection import RIMProjectionInputs, project_rim_as_dicts

# Personnel simulation helper import
from simulations.personnel_simulation import workcenters_to_template_df, template_df_to_workcenters

from pathlib import Path

# ---------------- MMH/FHR TEMPLATE + PARSE HELPERS ----------------

_MONTH_NAME_TO_NUM = {
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
}

def get_fy_date_range(fy: int):
    start = pd.Timestamp(year=fy - 1, month=10, day=1)
    end = pd.Timestamp(year=fy, month=9, day=30)
    return start, end

def build_federal_holidays_by_month(fy: int):
    start, end = get_fy_date_range(fy)
    cal = USFederalHolidayCalendar()
    holidays = cal.holidays(start=start, end=end)

    by_month = {}
    for ts in holidays:
        d = ts.date()
        by_month.setdefault(d.month, set()).add(d)

    return by_month

def parse_no_fly_dates(text: str):
    """
    Accepts comma, semicolon, or newline-separated YYYY-MM-DD dates.
    Returns a set of datetime.date objects.
    """
    parsed = set()
    if not text or not str(text).strip():
        return parsed

    raw_parts = []
    for chunk in str(text).replace(";", "\n").replace(",", "\n").splitlines():
        val = chunk.strip()
        if val:
            raw_parts.append(val)

    for item in raw_parts:
        try:
            parsed.add(datetime.strptime(item, "%Y-%m-%d").date())
        except ValueError:
            pass

    return parsed

def build_local_no_fly_by_month(date_set):
    by_month = {}
    for d in date_set:
        by_month.setdefault(d.month, set()).add(d)
    return by_month

def _template_path(*parts: str) -> Path:
    """
    Resolve templates/ path relative to spectre_web_app.py.
    """
    return Path(__file__).resolve().parent.joinpath("templates", *parts)

def load_mmh_fhr_template_df() -> "pd.DataFrame":
    """
    Loads templates/mmh_fhr_template.csv into a DataFrame.
    """
    p = _template_path("mmh_fhr_template.csv")
    if not p.exists():
        raise FileNotFoundError(f"Missing template file: {p}")
    return pd.read_csv(p)

def _normalize_month_to_num(val) -> int | None:
    """
    Accepts month as:
      - int (1..12)
      - 'October', 'Oct', '10', etc.
    Returns month number 1..12 or None.
    """
    if val is None:
        return None

    # numeric
    if isinstance(val, (int, float)) and not pd.isna(val):
        m = int(val)
        return m if 1 <= m <= 12 else None

    s = str(val).strip()
    if not s:
        return None

    # numeric string
    if s.isdigit():
        m = int(s)
        return m if 1 <= m <= 12 else None

    key = s.lower()
    return _MONTH_NAME_TO_NUM.get(key)

def parse_mmh_fhr_upload(df: "pd.DataFrame") -> dict[int, float]:
    """
    Expected columns:
      - Month
      - MMH/FHR   (factor)
    Returns: {month_num: factor_float}
    """
    if df is None or df.empty:
        return {}

    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    required = {"Month", "MMH/FHR"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"MMH/FHR template missing columns: {', '.join(sorted(missing))}")

    # Normalize months
    df["MonthNum"] = df["Month"].apply(_normalize_month_to_num)

    # Factor numeric
    df["MMH/FHR"] = pd.to_numeric(df["MMH/FHR"], errors="coerce").fillna(0.0)

    # Drop invalid months
    df = df[df["MonthNum"].notna()].copy()
    df["MonthNum"] = df["MonthNum"].astype(int)

    # If duplicates, keep last (user override)
    df = df.drop_duplicates(subset=["MonthNum"], keep="last")

    return {int(r["MonthNum"]): float(r["MMH/FHR"]) for _, r in df.iterrows()}

# ---------- Turn Factor Helpers ----------

def compute_turn_factor_from_patterns(patterns_for_week):
    """
    Compute Turn Factor and Turn Load from a list of daily pattern strings, e.g.:
      ["10x8", "8x6", "0x0", ...].

    Definition:
      ΣFirst  = sum of all first-go aircraft across the week
      ΣAll    = sum of all sorties across all goes (first + second + ...)

      Turn Factor (TF) = ΣAll / ΣFirst             (sorties per first-go jet)
      Turn Load        = TF - 1                    (extra sorties per first-go jet)

    Returns:
      (turn_factor, turn_load, total_first, total_all)
    """
    first_total = 0
    all_total   = 0

    for pat in patterns_for_week:
        # Extract all integer groups in the pattern string (handles NxM or NxMxK)
        nums = list(map(int, re.findall(r"(\d+)", str(pat))))
        if not nums:
            continue

        first_go = nums[0]
        other_go = nums[1:]  # all additional goes, if present

        first_total += first_go
        all_total   += first_go + sum(other_go)

    if first_total <= 0:
        return float("nan"), float("nan"), 0, all_total

    tf = all_total / first_total
    load = tf - 1.0
    return tf, load, first_total, all_total

# ---------- Page Setup ----------
st.set_page_config(page_title="SPECTRE Sortie Planner", layout="wide")

st.markdown(
    "<h1 style='text-align: center;'>✈️ SPECTRE: Sortie Planner & Execution Analysis Suite</h1>",
    unsafe_allow_html=True
)

# ---------- Load Logo ----------
try:
    logo = Image.open("spectre_logo.png")
    st.image(logo, width=200)
except FileNotFoundError:
    st.warning("Logo not found. Add 'spectre_logo.png' to app folder.")


#          Sidebar section label           
st.sidebar.markdown(" Simulation Modules ")

# ---------- Simulation Selector ----------
sim_options = [
    "SPECTRE Flight Manual",  # ELIF Placed under North Star Analysis
    "Weekly Simulation",
    "Personnel Simulation",
    "Mission Generation & Risk Solver",
    "Annual Historical Simulation",
    "RIM / North Star Analysis (beta)",
]
sim_choice = st.sidebar.selectbox("Choose Simulation Module", sim_options)

# ---------- WEEKLY SIMULATION ----------
if sim_choice == "Weekly Simulation":
    st.header("🗓️ Weekly Sortie Simulation")

    # --- Sidebar Inputs: Core structure (no inline RIM here) ---
    TAI = st.sidebar.number_input(
        "Total AC Inventory (TAI)",
        value=12,
        step=1,
        key="weekly_tai",
        help="Total aircraft on the books for this unit (training + backup)."
    )

    Overhead = st.sidebar.number_input(
        "Overhead AC (NMC total)",
        value=2,
        step=1,
        key="weekly_overhead",
        help="Total NMC aircraft that reduce effective possessed (EP) in this week."
    )

    ASD       = st.sidebar.number_input("Avg Sortie Duration (hrs)", value=1.9)
    Break_pct = st.sidebar.slider("Break Rate (%)", 0.0, 100.0, 16.6)
    GA_pct    = st.sidebar.slider("Ground Abort Rate (%)", 0.0, 100.0, 7.5)
    Fix8      = st.sidebar.slider("Fix Rate 8 Hr (%)", 0.0, 100.0, 25.0)
    Fix12     = st.sidebar.slider("Fix Rate 12 Hr (%)", 0.0, 100.0, 35.0)
    Fix24     = st.sidebar.slider("Fix Rate 24 Hr (%)", 0.0, 100.0, 45.0)
    WxAttr    = st.sidebar.slider("Weather Attrition (%)", 0.0, 100.0, 0.0)
    SortieAttr= st.sidebar.slider("Sortie Attrition (%)", 0.0, 100.0, 20.0)

    Trials    = st.sidebar.slider(
        "MC Trials",
        min_value=100,
        max_value=1000,
        value=500,
        step=100,
    )

    commit_thresh = st.sidebar.slider(
        "Commitment Rate Threshold (%)",
        min_value=0.0,
        max_value=100.0,
        value=65.0,
        help="Warn when daily commit rate exceeds this % of available aircraft"
    )

    # --- Turn Pattern Input ---
    num_weeks = st.number_input(
        "Number of Weeks",
        min_value=1, max_value=12, value=1, step=1,
        key="weekly_num_weeks",
    )
    all_weeks_patterns = []
    weekend_flags = []
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    for w in range(num_weeks):
        st.subheader(f"Week {w+1}")
        cols = st.columns(len(days))
        pattern = []
        for i, d in enumerate(days):
            default = "8x6" if i < 5 else "0x0"
            pattern.append(
                cols[i].text_input(
                    f"W{w+1}_{d}",
                    value=default,
                    key=f"weekly_turn_w{w+1}_{d}",
                )
            )
        all_weeks_patterns.append(pattern)
        weekend_flags.append(
            st.checkbox(
                f"Weekend duty W{w+1}",
                key=f"weekly_weekend_{w}"
            )
        )

    # --- Run button: store full multi-week trials in session state ---
    run_clicked = st.button("Run Weekly Simulation")

    if run_clicked:
        params = {
            "TAI": TAI,
            "Overhead": Overhead,
            "Break %": Break_pct,
            "GA %": GA_pct,
            "Fix-8 Hr": Fix8,
            "Fix-12 Hr": Fix12,
            "Fix-24 Hr": Fix24,
            "Wx Attr %": WxAttr,
            "Sortie Attr %": SortieAttr,
            "ASD (hrs)": ASD,
            "weeks": num_weeks,
            "turn_patterns": all_weeks_patterns,
            "weekend_duty": weekend_flags,
        }

        trials = run_weekly_simulation(params, Trials)

        # Store everything needed to re-slice without re-running
        st.session_state["weekly_trials_data"] = trials              # list of trials, each = list of weeks
        st.session_state["weekly_num_weeks_data"] = num_weeks
        st.session_state["weekly_patterns_data"] = all_weeks_patterns
        st.session_state["weekly_weekend_flags_data"] = weekend_flags

        # Default view to Week 1 on a fresh run
        st.session_state["weekly_selected_week"] = 1

    # --- Week selector: use stored num_weeks if available ---
    effective_weeks = int(st.session_state.get("weekly_num_weeks_data", num_weeks))
    selected_week = st.selectbox(
        "View Results for Week",
        list(range(1, effective_weeks + 1)),
        key="weekly_selected_week",
    )

    # --- Display Results if Available ---
    if "weekly_trials_data" in st.session_state:
        trials_data = st.session_state["weekly_trials_data"]

        # Guard: if something weird got stored, bail cleanly
        if isinstance(trials_data, int):
            st.error("Weekly trials data is malformed. Please rerun the Weekly Simulation.")
            st.stop()

        sel_w = int(selected_week)  # 1-based index

        # Use patterns / weekend flags from the run, not current sidebar
        patterns_run = st.session_state.get("weekly_patterns_data", all_weeks_patterns)
        weekend_flags_run = st.session_state.get("weekly_weekend_flags_data", weekend_flags)

        # Safety: clamp selected week to available weeks
        max_weeks_from_data = len(trials_data[0]) if trials_data and isinstance(trials_data[0], list) else effective_weeks
        sel_w = max(1, min(sel_w, max_weeks_from_data))

        # Slice out the selected week from all trials
        week_results = [trial[sel_w - 1] for trial in trials_data]
        df = pd.DataFrame(week_results)

        days = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]

        # ── Compute daily scheduled sorties from *stored* patterns ──────
        raw_patterns = patterns_run[sel_w - 1]  # e.g. ["10x8","10x8","8x6","8x6","8x6","0x0","0x0"]
        daily_sched_matrix = np.array([
            [sum(map(int, re.findall(r"\d+", pat))) for pat in raw_patterns]
            for _ in week_results
        ])
        avg_sched = daily_sched_matrix.mean(axis=0)

        # ── Compute avg flown per day by subtracting losses ─────────────
        daily_losses = [r["daily_losses"] for r in week_results]
        avg_flown = np.mean([
            [
                sched
                - loss["weather"]
                - loss["ground_aborts"]
                - loss["sortie_attr"]
                - loss["mnd"]
                for sched, loss in zip(sched_row, loss_row)
            ]
            for sched_row, loss_row in zip(daily_sched_matrix, daily_losses)
        ], axis=0)

        # ── Availability (start / end) ───────────────────────────────────
        avg_start = np.stack(df["daily_available_start"].values).mean(axis=0)
        avg_end   = np.stack(df["daily_available_end"].values).mean(axis=0)

        # ── Parse turn patterns into first/second-go lists ───────────────
        go_lists = [
            list(map(int, re.findall(r"(\d+)", pat)))
            for pat in raw_patterns
        ]
        first_go_vals  = [gl[0] if len(gl) >= 1 else 0 for gl in go_lists]
        second_go_vals = [gl[1] if len(gl) >= 2 else 0 for gl in go_lists]

        # ── Enhanced Over-commitment Alerts ─────────────────────────────
        with st.expander("⚠️ Alerts & Warnings (click to collapse)", expanded=True):
            for idx, day in enumerate(days):
                first_go = int(first_go_vals[idx]) if idx < len(first_go_vals) else 0
                avail = avg_start[idx]
                commit_pct = (first_go / avail * 100) if avail > 0 else 0
                if first_go > 0 and commit_pct > commit_thresh:
                    st.warning(
                        f"High commitment on {day}: "
                        f"{first_go} sorties ÷ {avail:.1f} AC → {commit_pct:.0f}% "
                        f"(threshold={commit_thresh:.0f}%)"
                    )

        # ── RISK METRICS & SUGGESTIONS (Revised) ────────────────────────
        mnd_events   = [r.get("mnd", 0) for r in week_results]
        abort_events = [r.get("ground_aborts", 0) for r in week_results]

        avg_mnd    = float(np.mean(mnd_events)) if mnd_events else 0.0
        avg_aborts = float(np.mean(abort_events)) if abort_events else 0.0

        # Probability of at least one event in a week
        p_any_mnd   = 100.0 * sum(1 for x in mnd_events   if x > 0) / len(mnd_events)   if mnd_events   else 0.0
        p_any_abort = 100.0 * sum(1 for x in abort_events if x > 0) / len(abort_events) if abort_events else 0.0

        risk_msg = (
            f"Avg MNDs/week: {avg_mnd:.2f} | Avg Aborts/week: {avg_aborts:.2f}  \n"
            f"P(any MND): {p_any_mnd:.1f}% | P(any abort): {p_any_abort:.1f}%"
        )

        if p_any_mnd > 20 or avg_mnd >= 1.0:
            st.error(risk_msg + " → HIGH MND risk.")
        elif p_any_mnd > 5 or avg_mnd > 0.25:
            st.warning(risk_msg + " → Moderate MND risk.")
        else:
            st.success(risk_msg + " → Low MND risk 👍")

        if (p_any_mnd > 5 or avg_mnd > 0.25) and not weekend_flags_run[sel_w - 1]:
            st.info("💡 Suggestion: enable Weekend Duty for repairs.")
        if any(s > 0.9 * a for s, a in zip(avg_sched, avg_end)):
            st.info("💡 Suggestion: reduce daily pattern to build buffer.")
        if df["fix_completed"].mean() < df["breaks"].mean():
            st.info("💡 Suggestion: increase short-turn fix rates.")

        # ── Turn-Factor Calculation (fleet-level) ──────────────────────
        sum_first = sum(first_go_vals)
        sum_second = sum(second_go_vals)
        if sum_first > 0:
            turn_factor = (sum_first + sum_second) / sum_first
        else:
            turn_factor = float("nan")

        st.info(
            f"🔄 Turn Factor (TF): "
            f"({sum_first} + {sum_second}) / {sum_first or 1} = "
            f"{turn_factor:.2f}  \n"
            f"→ Sum of First-Go={sum_first}, Second-Go={sum_second}"
        )

        # Share TF with the RIM / NS module
        try:
            st.session_state["weekly_turn_factor"] = float(turn_factor)
        except Exception:
            pass


        # --- Display Results & Charts ---
        st.subheader(f"📊 Weekly Results — Week {sel_w}")
        
        col1, col2, col3, col4 = st.columns(4)
        
        # 1) Sorties Flown Distribution
        with col1:
            flown = df["flown"]
            fig1 = go.Figure()
            fig1.add_trace(go.Histogram(x=flown, nbinsx=15, name="Flown"))
            fig1.update_layout(
                title="Sorties Flown Distribution",
                xaxis_title="Sorties Flown",
                yaxis_title="Frequency"
            )
            st.plotly_chart(fig1, use_container_width=True)
        
        # 2) Scheduled vs Avg Flown
        with col2:
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=days, y=avg_sched, mode="lines+markers", name="Scheduled"))
            fig2.add_trace(go.Scatter(x=days, y=avg_flown, mode="lines+markers", name="Avg Flown"))
            fig2.update_layout(
                title="Scheduled vs Avg Flown",
                xaxis_title="Day",
                yaxis_title="Sorties"
            )
            st.plotly_chart(fig2, use_container_width=True)
        
        # 3) Daily Aircraft Availability
        with col3:
            # Build availability band between start and end of day
            fig3 = go.Figure()
        
            # Upper bound (End‑of‑day availability)
            fig3.add_trace(go.Scatter(
                x=days,
                y=avg_end,
                mode="lines",
                name="End‑of‑Day Avail",
                line=dict(width=2)
            ))
        
            # Lower bound (Start‑of‑day availability)
            fig3.add_trace(go.Scatter(
                x=days,
                y=avg_start,
                mode="lines",
                name="Start‑of‑Day Avail",
                line=dict(width=2)
            ))
        
            # Fill area between start and end
            fig3.add_trace(go.Scatter(
                x=days + days[::-1],
                y=list(avg_end) + list(avg_start[::-1]),
                fill='toself',
                fillcolor='rgba(0,100,200,0.2)',
                line=dict(color='rgba(255,255,255,0)'),
                showlegend=False
            ))
        
            fig3.update_layout(
                title="Avg Daily Availability (Start → End)",
                xaxis_title="Day of Week",
                yaxis_title="Aircraft Available",
                legend=dict(yanchor="top", y=0.98, xanchor="right", x=0.98)
            )
            st.plotly_chart(fig3, use_container_width=True)

        # 4) Breaks vs Fix Completions
        with col4:
            breaks_mean = df["breaks"].mean()
            fixes_mean  = df["fix_completed"].mean()
            breaks_std  = df["breaks"].std()
            fixes_std   = df["fix_completed"].std()
        
            fig4 = go.Figure()
            fig4.add_trace(go.Bar(
                x=["Breaks","Fixes"],
                y=[breaks_mean, fixes_mean],
                error_y=dict(type="data", array=[breaks_std, fixes_std]),
                marker_color=["salmon","skyblue"]
            ))
            fig4.update_layout(
                title="Avg Breaks vs Fix Completions",
                yaxis_title="Count"
            )
            st.plotly_chart(fig4, use_container_width=True)

        # --- Compute Weekly Hours Flown ---
        df["hours_flown"] = df["flown"] * ASD

        # --- Final Summary Table ---
        st.dataframe(df.describe().transpose())

# ---------- PERSONNEL SIMULATION ----------
elif sim_choice == "Personnel Simulation":
    import plotly.graph_objects as go

    st.header("👥 Personnel Capacity Simulation")

    # — Sidebar Basic Params —
    TAI    = st.sidebar.number_input("TAI (# Aircraft)", value=12, step=1)
    ASD = st.sidebar.number_input("Avg Sortie Duration (hrs)", value=3.5, min_value=0.1, step=0.1, help="Average Sortie Duration (hrs)")
    shifts = st.sidebar.number_input("Shifts", min_value=1, max_value=10, value=1, step=1)
    lps    = st.sidebar.number_input("Labor Hrs/Sortie", value=10.0)
    TrialsP = 500

    # --- Timeframe is locked to Full FY for normal users ---
    mode = "Full FY"
    
    # Optional: debug-only toggle (OFF by default)
    DEBUG_SINGLE_MONTH = True  # <-- set True only when you want to test
    
    if DEBUG_SINGLE_MONTH:
        with st.expander("Advanced: Single Month (debug only)"):
            if st.checkbox("Enable Single Month Mode", value=False, key="dbg_single_month_toggle"):
                mode = "Single Month"
    
    if mode == "Full FY":
        months = list(range(1, 13))
        month_names = [calendar.month_abbr[m] for m in months]
        default_om = [20] * 12
        default_goals = [80] * 12
    
        planning_df = pd.DataFrame({
            "Month": month_names,
            "O&M Days": default_om,
            "Goal Sorties": default_goals
        })
        with st.expander("🗓️ O&M Days & Goals Planning Matrix", expanded=True):
            st.caption("Edit O&M Days or monthly sortie goals as needed. One row per month.")
            edited_plan = st.data_editor(
                planning_df,
                use_container_width=True,
                hide_index=True,
                num_rows="fixed",
                key="personnel_om_matrix"
            )
        om_days = {i+1: int(edited_plan.loc[i, "O&M Days"]) for i in range(12)}
        month_goals = {i+1: int(edited_plan.loc[i, "Goal Sorties"]) for i in range(12)}
        sim_months_list = list(range(1, 13))
    
    else:
        st.subheader("O&M Days & Goal — Single Month")
        month = st.selectbox("Month", list(range(1,13)))
        om_days     = {month: st.number_input("O&M days", value=20, min_value=0)}
        month_goals = {month: st.number_input("Sortie goal", value=0, min_value=0)}
        sim_months_list = [month]

    st.subheader("🗓️ Monthly Personnel Status (Planned Absences)")
    st.caption("Adjust percentages by month to account for leave surges, TDYs, or 'Out-of-Hide' support tasks.")
    
    # Create the planning dataframe for personnel drains
    drain_months = [calendar.month_abbr[m] for m in sim_months_list]
    drain_df = pd.DataFrame({
        "Month": drain_months,
        "Leave %": [10] * len(drain_months),
        "TDY %": [5] * len(drain_months),
        "Out-of-Hide %": [10] * len(drain_months),  # CTK, CSS, support tasks
        "Deploy %": [2] * len(drain_months)
    })
    
    edited_drain = st.data_editor(
        drain_df,
        use_container_width=True,
        hide_index=True,
        key="monthly_drain_matrix"
    )
    
    # Convert edited data into a lookup dictionary for the simulation
    monthly_drain_map = {}
    for i, m in enumerate(sim_months_list):
        monthly_drain_map[m] = {
            "leave": float(edited_drain.loc[i, "Leave %"]) / 100.0,
            "tdy": float(edited_drain.loc[i, "TDY %"]) / 100.0,
            "deploy": float(edited_drain.loc[i, "Deploy %"]) / 100.0,
            "oom": float(edited_drain.loc[i, "Out-of-Hide %"]) / 100.0,
        }

    # ---------- MMH/FHR INPUTS (Phase 1B) ----------
    st.subheader("🔧 MMH/FHR (Maintenance Man-Hours per Flying Hour)")
    st.caption("Optional. Upload a month-by-month MMH/FHR factor (FY view: Oct → Sep).")

    # FY month order (labels shown to user)
    fy_month_order = ["October","November","December","January","February","March","April","May","June","July","August","September"]

    # Template dataframe (Month, MMH/FHR)
    mmh_template_df = pd.DataFrame({
        "Month": fy_month_order,
        "MMH/FHR": [0.0] * 12
    })

    st.download_button(
        "⬇️ Download MMH/FHR Template (CSV)",
        data=mmh_template_df.to_csv(index=False).encode("utf-8"),
        file_name="spectre_mmh_fhr_template.csv",
        mime="text/csv",
        key="dl_mmhfhr_template_personnel",
    )

    uploaded_mmh = st.file_uploader(
        "📤 Upload MMH/FHR Template (CSV or XLSX)",
        type=["csv", "xlsx"],
        accept_multiple_files=False,
        key="upl_mmhfhr_template_personnel",
    )

    # Default: empty map (means “don’t apply MMH/FHR adjustment yet”)
    mmh_fhr_map = {}

    def _month_name_to_int(x: str) -> int:
        """Coerce month name/abbr/number to int 1..12. Returns 0 if invalid."""
        if x is None:
            return 0
        s = str(x).strip()
        if not s:
            return 0

        # numeric month?
        try:
            n = int(float(s))
            if 1 <= n <= 12:
                return n
        except Exception:
            pass

        s_low = s.lower()
        # full match / startswith match vs calendar month names
        for m in range(1, 13):
            if s_low == calendar.month_name[m].lower() or s_low == calendar.month_abbr[m].lower():
                return m
            if calendar.month_name[m].lower().startswith(s_low) or calendar.month_abbr[m].lower().startswith(s_low):
                return m
        return 0

    mmh_fhr_map = st.session_state.get("personnel_mmh_fhr_map", {})
    if uploaded_mmh is not None:
        try:
            if uploaded_mmh.name.lower().endswith(".csv"):
                df_mmh = pd.read_csv(uploaded_mmh)
            else:
                df_mmh = pd.read_excel(uploaded_mmh)

            # normalize column names
            df_mmh.columns = [str(c).strip() for c in df_mmh.columns]

            required = {"Month", "MMH/FHR"}
            missing = required - set(df_mmh.columns)
            if missing:
                st.error(f"MMH/FHR template missing column(s): {', '.join(sorted(missing))}")
            else:
                # clean
                df_mmh = df_mmh.copy()
                df_mmh["Month"] = df_mmh["Month"].astype(str).str.strip()
                df_mmh["MMH/FHR"] = pd.to_numeric(df_mmh["MMH/FHR"], errors="coerce").fillna(0.0)

                # build map: month_int -> factor
                tmp = {}
                for _, r in df_mmh.iterrows():
                    m_int = _month_name_to_int(r["Month"])
                    if m_int:
                        tmp[m_int] = float(r["MMH/FHR"])

                mmh_fhr_map = tmp

                st.session_state["personnel_mmh_fhr_map"] = mmh_fhr_map
                st.success(f"Loaded MMH/FHR for {len(mmh_fhr_map)} month(s).")
                st.dataframe(df_mmh, use_container_width=True)

        except Exception as e:
            st.error(f"Could not read MMH/FHR upload: {e}")

    # — Absence & UTE Rates —
    st.subheader("Absence & Skill Factors")
    c1, c2, c3 = st.columns(3)
    
    with c1:
        # We define these here so they are always available to the button below
        leave_rate_input = st.number_input("Leave rate", value=0.10, min_value=0.0, max_value=1.0)
        tdy_rate_input   = st.number_input("TDY rate",   value=0.05, min_value=0.0, max_value=1.0)
    with c2:
        deploy_rate_input = st.number_input("Deploy rate", value=0.02, min_value=0.0, max_value=1.0)
    with c3:
        st.caption("👩‍💻 UTE (hrs/day) per skill level")
        # THESE ARE THE CRITICAL DEFINITIONS
        ute3 = st.number_input("3-lvl UTE", value=0.25)
        ute5 = st.number_input("5-lvl UTE", value=0.50)
        ute7 = st.number_input("7-lvl UTE", value=0.90)

    st.subheader("Workcenters (Authorized vs Assigned)")

    # --- Template download/upload ---
    template_df = pd.DataFrame([
        {"shop": s, "auth_3":0, "auth_5":0, "auth_7":0, "asgn_3":0, "asgn_5":0, "asgn_7":0}
        for s in ["Avionics", "Crew Chiefs", "Engines", "Electrics", "Sheet Metal", "Age", "NDI", "CTK", "Life Support"]
    ])
    
    st.download_button(
        "⬇️ Download Workcenter Template (CSV)",
        data=template_df.to_csv(index=False).encode("utf-8"),
        file_name="spectre_workcenters_template.csv",
        mime="text/csv",
    )
    
    # --- Upload (Primary Method) ---
    uploaded_wc = st.file_uploader(
        "📤 Upload Workcenter Template (CSV or XLSX)",
        type=["csv", "xlsx"],
        key="upl_wc_template_personnel",
    )
    
    uploaded_df = None
    
    if uploaded_wc is not None:
        try:
            if uploaded_wc.name.lower().endswith(".csv"):
                uploaded_df = pd.read_csv(uploaded_wc)
            else:
                uploaded_df = pd.read_excel(uploaded_wc)
    
            uploaded_df.columns = [c.strip().lower() for c in uploaded_df.columns]
            st.success(f"Loaded {len(uploaded_df)} workcenters from template.")
            st.dataframe(uploaded_df, use_container_width=True)
    
        except Exception as e:
            st.error(f"Could not read uploaded file: {e}")
            uploaded_df = None
    
    
    # --- Optional Manual Fallback (Hidden by Default) ---
    allow_manual = st.checkbox(
        "Manually enter workcenters (backup method)",
        value=False,
        key="personnel_allow_manual",
    )
    
    wc_list = []
    
    if uploaded_df is not None and not uploaded_df.empty:
        for _, r in uploaded_df.iterrows():
            shop = str(r.get("shop", "")).strip()
            if shop:
                wc_list.append({
                    "shop": shop,
                    "asn": {
                        "3": float(r.get("asgn_3", 0)),
                        "5": float(r.get("asgn_5", 0)),
                        "7": float(r.get("asgn_7", 0)),
                    },
                    "auth": {
                        "3": float(r.get("auth_3", 0)),
                        "5": float(r.get("auth_5", 0)),
                        "7": float(r.get("auth_7", 0)),
                    },
                })
    
    elif allow_manual:
        n_wcs = st.number_input("How many workcenters?", 1, 50, 5, key="personnel_n_wcs")
    
        for i in range(n_wcs):
            st.markdown(f"**Workcenter #{i+1}**")
            cols = st.columns([2, 1, 1, 1, 1, 1, 1])
    
            shop = cols[0].text_input("Shop", key=f"personnel_wc_shop_{i}")
    
            a3 = cols[1].number_input("A3", min_value=0.0, value=0.0, key=f"personnel_wc_a3_{i}")
            a5 = cols[2].number_input("A5", min_value=0.0, value=0.0, key=f"personnel_wc_a5_{i}")
            a7 = cols[3].number_input("A7", min_value=0.0, value=0.0, key=f"personnel_wc_a7_{i}")
    
            s3 = cols[4].number_input("S3", min_value=0.0, value=0.0, key=f"personnel_wc_s3_{i}")
            s5 = cols[5].number_input("S5", min_value=0.0, value=0.0, key=f"personnel_wc_s5_{i}")
            s7 = cols[6].number_input("S7", min_value=0.0, value=0.0, key=f"personnel_wc_s7_{i}")
    
            if shop.strip():
                wc_list.append({
                    "shop": shop.strip(),
                    "asn": {"3": s3, "5": s5, "7": s7},
                    "auth": {"3": a3, "5": a5, "7": a7},
                })
    
    else:
        st.info("Upload a workcenter template to proceed (or enable manual entry).")

    auth_workcenters = {
        wc["shop"]: wc["auth"]
        for wc in wc_list
        if sum(wc["auth"].values()) > 0
    }

    workcenters = {
        wc["shop"]: wc["asn"]
        for wc in wc_list
        if sum(wc["asn"].values()) > 0 or sum(wc["auth"].values()) > 0
    }
    
    # — Run Simulation —
    if st.button("Run Personnel Simulation"):

        # 1) Bundle UTE rates
        ute_dict = {"3": ute3, "5": ute5, "7": ute7}

        # 2) Pull MMH/FHR month map (persisted from upload)
        mmh_fhr_map = st.session_state.get("personnel_mmh_fhr_map", {}) or {}

        # 3) Build month -> labor_hours_per_sortie override: LPS = (MMH/FHR) * ASD
        month_lps_map = {}
        for m in sim_months_list:
            mmh = float(mmh_fhr_map.get(m, 0.0))
            if mmh > 0:
                month_lps_map[m] = mmh * float(ASD)

        if month_lps_map:
            st.caption("Derived LPS by month (MMH/FHR × ASD):")
            st.write({calendar.month_abbr[m]: round(v, 2) for m, v in month_lps_map.items()})

        # (Optional but handy for debugging)
        st.session_state["personnel_month_lps_map"] = month_lps_map

        # 4) Final parameter package
        params = {
            "TAI": TAI,
            "months": sim_months_list,
            "om_days": om_days,
            "month_goals": month_goals,

            "ute_rates": ute_dict,
            "labor_hours_per_sortie": float(lps),                 # global fallback
            "month_labor_hours_per_sortie": month_lps_map,        # month overrides (optional)
            "month_mmh_fhr": mmh_fhr_map,                         # optional: reporting

            "workcenters": workcenters,
            "auth_workcenters": auth_workcenters,
            "monthly_drain": monthly_drain_map,

            # ✅ Global fallback rates
            "leave_rate": float(leave_rate_input),
            "tdy_rate": float(tdy_rate_input),
            "deploy_rate": float(deploy_rate_input),
        }

        per_results = run_personnel_simulation(params, trials=TrialsP)
        
        # 4. Process the results for the frontend
        # We use trial 0 for the main display table
        df_per = pd.DataFrame(per_results[0]).set_index("month")
        
        # Ensure FY Order (Oct -> Sep)
        fy_order = [10, 11, 12, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        months_fy = [m for m in fy_order if m in df_per.index]
        df_per_fy = df_per.loc[months_fy].copy()
        
        # Save to session state (store FY-ordered df for visuals)
        st.session_state["personnel_results"] = per_results
        st.session_state["personnel_df"] = df_per_fy
        st.session_state["personnel_month_goals"] = month_goals
        st.session_state["personnel_sim_months"] = sim_months_list
        st.session_state["personnel_mmh_fhr_map_used"] = st.session_state.get("personnel_mmh_fhr_map", {})
        
        st.success("✅ Results updated with Manning Health metrics!")

    # ---------- RESULTS / VISUALS (OUTSIDE THE BUTTON) ----------
    if "personnel_df" in st.session_state and "personnel_results" in st.session_state:
        df_out = st.session_state["personnel_df"]
        per_results = st.session_state["personnel_results"]
        month_goals_cached = st.session_state.get("personnel_month_goals", {})
        sim_months = st.session_state.get("personnel_sim_months", df_out.index.tolist())
    
        months_list = df_out.index.tolist()  # FY ordered if you stored df_per_fy
        month_labels = [calendar.month_abbr[m] for m in months_list]
    
        # ---- Helpers ----
        def _col_ok(col: str) -> bool:
            return col in df_out.columns
    
        def _safe_cols(cols):
            return [c for c in cols if c in df_out.columns]
    
        # Build month -> sim index map so FY view still pulls correct sim month
        month_to_sim_idx = {m: i for i, m in enumerate(sim_months)}
    
        # --- 1) TOP LEVEL METRIC CARDS ---
        st.write("### 🎖️ Personnel Health Summary")
        c1, c2, c3 = st.columns(3)
    
        avg_health = df_out["manning_health"].mean() if _col_ok("manning_health") else 0.0
    
        if _col_ok("wrench_turners") and _col_ok("assigned_total") and df_out["assigned_total"].sum() > 0:
            avg_ready = df_out["wrench_turners"].sum() / df_out["assigned_total"].sum()
        else:
            avg_ready = 0.0
    
        avg_sorties = df_out["sorties_supported"].mean() if _col_ok("sorties_supported") else 0.0
    
        c1.metric("Manning Health", f"{avg_health:.1%}", help="Assigned vs Authorized")
        c2.metric("Mission-Ready Rate", f"{avg_ready:.1%}", help="Effective wrench-turners after leave and noise")
        c3.metric("Avg Sorties/Mo", f"{avg_sorties:.1f}")
    
        # --- 2) THE MANNING FUNNEL ---
        st.subheader("📊 The Manning Funnel: Auth vs. Asgn vs. Ready")
    
        fig_funnel = go.Figure()
    
        if _col_ok("assigned_total"):
            fig_funnel.add_trace(go.Bar(
                x=month_labels, y=df_out["assigned_total"],
                name="Total Assigned", marker_color="lightgray"
            ))
    
        if _col_ok("wrench_turners"):
            fig_funnel.add_trace(go.Bar(
                x=month_labels, y=df_out["wrench_turners"],
                name="Effective Wrench Turners", marker_color="#2ecc71"
            ))
    
        if _col_ok("auth_total"):
            fig_funnel.add_trace(go.Scatter(
                x=month_labels, y=df_out["auth_total"],
                name="Authorized Strength", line=dict(color="#e74c3c", dash="dash", width=3)
            ))
    
        fig_funnel.update_layout(
            barmode="overlay",
            title="Personnel Availability (Accounting for Noise & Absences)",
            xaxis_title="Month",
            yaxis_title="Personnel Count",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_funnel, use_container_width=True, key="personnel_funnel_main")
    
        # --- 3) BOTTLENECK ALERTS ---
        st.subheader("⚠️ Bottleneck Alerts")
        if _col_ok("shortfall"):
            shortfalls = df_out[df_out["shortfall"] == True]
            if not shortfalls.empty:
                for m, row in shortfalls.iterrows():
                    lim_val = row.get("limiting_shop_sorties")
                    lim_txt = f"{lim_val:.1f}" if isinstance(lim_val, (int, float)) else "N/A"
                    st.warning(
                        f"**{calendar.month_abbr[m]}**: Limited by **{row.get('limiting_shop','N/A')}** "
                        f"({lim_txt} sorties supported)"
                    )
            else:
                st.info("No shortfalls detected in the FY view.")
        else:
            st.info("Shortfall logic not present in output (no alerts to display).")
    
        # --- 4) DATA TABLE ---
        with st.expander("📄 View Detailed Monthly Data Table"):
            show_cols = _safe_cols([
                "auth_total", "assigned_total", "manning_health",
                "present_people", "wrench_turners",
                "available_hours", "sorties_supported",
                "shortfall", "limiting_shop", "limiting_shop_sorties",
                "ppl_per_ac",
            ])
            if show_cols:
                st.dataframe(df_out[show_cols], use_container_width=True)
            else:
                st.info("No recognized columns to display yet.")
    
        # --- 5) TRENDS & HEATMAP ---
        col_l, col_r = st.columns(2)
    
        with col_l:
            if _col_ok("sorties_supported"):
                fig1 = go.Figure()
                fig1.add_trace(go.Scatter(
                    x=month_labels, y=df_out["sorties_supported"],
                    mode="lines+markers", name="Supported"
                ))
                fig1.add_trace(go.Scatter(
                    x=month_labels,
                    y=[month_goals_cached.get(m, 0) for m in months_list],
                    mode="lines+markers", name="Goal", line=dict(dash="dash")
                ))
                fig1.update_layout(title="Sortie Trend (FY Order)", xaxis_title="Month", yaxis_title="Sorties")
                st.plotly_chart(fig1, use_container_width=True, key="personnel_sortie_trend")
            else:
                st.info("No sorties_supported column available for trend chart.")
    
        with col_r:
            # Heatmap uses shop_details returned from the sim (per_results[0])
            # Use shops from the first month that contains shop_details, so we don't depend on 'workcenters' variable.
            first_with_details = next((item for item in (per_results[0] if per_results else []) if "shop_details" in item), None)
            shops = sorted((first_with_details.get("shop_details", {}).keys() if first_with_details else []))
    
            if shops:
                heatmap_data = []
                for shop in shops:
                    row_util = []
                    for m in months_list:
                        # Find matching month in the first trial
                        m_data = next((item for item in per_results[0] if item.get("month") == m), None)
                        if m_data and "shop_details" in m_data:
                            detail = m_data["shop_details"].get(shop, {})
                            hrs_avail = float(detail.get("hrs_avail", 0.0))
                            hrs_req = float(detail.get("hrs_req", 0.0))
                            util = (hrs_req / hrs_avail * 100.0) if hrs_avail > 0 else 0.0
                            row_util.append(round(util, 1))
                        else:
                            row_util.append(0.0)
                    heatmap_data.append(row_util)
    
                fig_heat = go.Figure(data=go.Heatmap(
                    z=heatmap_data,
                    x=month_labels,
                    y=shops,
                    colorscale="RdYlGn",
                    reversescale=True,
                    zmin=0, zmax=110
                ))
                fig_heat.update_layout(title="Shop Utilization (%)", xaxis_title="Month")
                st.plotly_chart(fig_heat, use_container_width=True, key="personnel_util_heatmap")
            else:
                st.info("No shop_details available yet for heatmap.")
    
        # --- 6) MONTE CARLO DETAIL ---
        st.subheader("📊 Monte Carlo Distribution")
        vis_month = st.selectbox(
            "Select Month for Detail",
            options=months_list,
            format_func=lambda m: calendar.month_abbr[m],
            key="personnel_mc_selector",
        )
    
        sim_idx = month_to_sim_idx.get(vis_month, None)
        if sim_idx is None:
            st.warning("Selected month was not found in the simulation month list.")
        else:
            month_values = [trial[sim_idx].get("sorties_supported", 0) for trial in per_results]
            fig2 = go.Figure(data=[go.Histogram(x=month_values, nbinsx=20)])
            fig2.update_layout(
                title=f"Sortie Confidence: {calendar.month_abbr[vis_month]}",
                xaxis_title="Sorties",
                yaxis_title="Frequency"
            )
            st.plotly_chart(fig2, use_container_width=True, key=f"personnel_mc_hist_{vis_month}")
    
    else:
        st.info("Run the Personnel Simulation to view results.")


elif sim_choice == "Mission Generation & Risk Solver":
    import plotly.graph_objects as go
    from scipy import stats
    import numpy as np

    st.header("🚀 Mission Generation & Risk Solver")
    st.markdown(
        "**'I need to get X jets out of here.'**\n\n"
        "Calculate the generation requirement to guarantee mission success based on attrition risk."
    )

    # ==========================================
    # 1. SCENARIO INPUTS
    # ==========================================
    with st.expander("⚙️ Scenario Parameters", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("##### 🎯 The Objective")
            target_x = st.number_input(
                "Required Jets (Airborne/Departing)", 
                min_value=1, value=12, 
                help="The absolute minimum number of jets that must successfully launch."
            )
            
            sched_n = st.number_input(
                "Current Plan (Generation Total)", 
                min_value=0, value=14, 
                help="How many jets you are currently planning to cock/generate."
            )
        
        with c2:
            st.markdown("##### ⚡ Friction")
            attrition = st.slider(
                "Expected Attrition Rate %", 
                0.0, 30.0, 10.0, step=0.5,
                help="Percentage of generation that typically ground aborts or spares out."
            ) / 100.0
            
            # Simple context for confidence intervals
            data_depth = st.select_slider(
                "Confidence in Attrition Data",
                options=["Low (1 Mo)", "Medium (6 Mos)", "High (1 Yr)", "Very High (Multi-Yr)"],
                value="High (1 Yr)"
            )
            
            # Map for backend stats
            ss_map = {"Low (1 Mo)": 200, "Medium (6 Mos)": 1000, "High (1 Yr)": 2000, "Very High (Multi-Yr)": 5000}
            sample_size = ss_map[data_depth]

    # ==========================================
    # 2. THE SOLVER (How many do I need?)
    # ==========================================
    # We iterate up from the target until we hit the confidence thresholds
    p = 1.0 - attrition
    
    def get_required_gen(target, success_rate, confidence):
        # Start with the target number and add spares until prob >= confidence
        n_guess = target
        while stats.binom.sf(target - 1, n_guess, success_rate) < confidence:
            n_guess += 1
            if n_guess > target + 50: # Safety break
                return n_guess
        return n_guess

    req_90 = get_required_gen(target_x, p, 0.90)
    req_95 = get_required_gen(target_x, p, 0.95)
    req_99 = get_required_gen(target_x, p, 0.99)

    # ==========================================
    # 3. CURRENT PLAN ASSESSMENT
    # ==========================================
    # Safety Gate
    if sched_n < target_x:
        st.warning(f"⚠️ **Plan Invalid:** Your Generation ({sched_n}) is less than your Requirement ({target_x}).")
        st.stop()

    prob_success = stats.binom.sf(target_x - 1, sched_n, p)
    expected_aborts = sched_n * attrition

    # Worst Case Logic (Confidence Interval)
    ci_level = 0.95
    z = stats.norm.ppf((1 + ci_level) / 2)
    margin = z * np.sqrt((p * (1 - p)) / sample_size)
    p_worst = max(0, p - margin)
    prob_worst = stats.binom.sf(target_x - 1, sched_n, p_worst)

    # --- METRICS ROW ---
    st.markdown("### 📋 Risk Assessment")
    m1, m2, m3 = st.columns(3)
    
    # 1. Probability
    color = "normal" if prob_success >= 0.90 else "off" if prob_success >= 0.75 else "inverse"
    m1.metric("Success Probability", f"{prob_success:.1%}", 
              f"{'Solid Plan' if prob_success > 0.9 else 'Risk Exists'}", delta_color=color)
    
    # 2. Spares Tax
    spares = sched_n - target_x
    m2.metric("Spares Generated", f"{spares}", f"Exp. Aborts: {expected_aborts:.1f}", delta_color="off")
    
    # 3. Recommendation (The Solver Output)
    if prob_success >= 0.95:
        rec_text = "Mainatin Current Gen"
    elif sched_n >= req_90:
        rec_text = f"Add {req_95 - sched_n} to reach 95%"
    else:
        rec_text = f"Add {req_90 - sched_n} to reach 90%"
        
    m3.metric("Recommendation", f"Gen {req_95}", rec_text)

    # ==========================================
    # 4. THE GENERATION MATRIX (The "Menu")
    # ==========================================
    # This chart explicitly answers: "How many do I need?"
    st.markdown("#### 🛡️ Generation Requirements Menu")
    st.caption("How many jets you need to generate to achieve specific certainty levels:")
    
    # Create 3 columns for the "Menu"
    g1, g2, g3 = st.columns(3)
    g1.info(f"**90% Certainty**\n\nGenerate **{req_90}** Jets\n\n*(+{req_90 - target_x} Spares)*")
    g2.success(f"**95% Certainty**\n\nGenerate **{req_95}** Jets\n\n*(+{req_95 - target_x} Spares)*")
    g3.warning(f"**99% Certainty**\n\nGenerate **{req_99}** Jets\n\n*(+{req_99 - target_x} Spares)*")

    # --- DISTRIBUTION CHART ---
    # Simplified chart for context
    with st.expander("Show Probability Distribution Chart", expanded=False):
        x_vals = np.arange(0, sched_n + 1)
        y_vals = stats.binom.pmf(x_vals, sched_n, p)
        colors = ['#e74c3c' if k < target_x else '#2ecc71' for k in x_vals]
        
        fig = go.Figure(go.Bar(
            x=x_vals, y=y_vals, marker_color=colors,
            hovertemplate="Successes: %{x}<br>Prob: %{y:.1%}<extra></extra>"
        ))
        fig.add_vline(x=target_x - 0.5, line_dash="dash", line_color="black", annotation_text="Requirement")
        
        # Smart Zoom
        expected = sched_n * p
        zoom_min = max(0, int(expected - 5))
        zoom_max = min(sched_n + 1, int(expected + 5))
        if zoom_max <= zoom_min: zoom_min, zoom_max = 0, sched_n+1

        fig.update_layout(
            title="Outcome Probability", xaxis_title="Successful Jets", yaxis_title="Probability",
            xaxis_range=[zoom_min, zoom_max], height=300, margin=dict(t=30, b=10)
        )
        st.plotly_chart(fig, use_container_width=True)

# ─── ANNUAL HISTORICAL SIMULATION ───────────────────────────────────
elif sim_choice == "Annual Historical Simulation":
    import calendar
    import pandas as pd
    import numpy as np
    from simulations.utils import calculate_monthly_rates
    from simulations.historical_annual import HistoricalAnnualSimulation

    st.header("📅 Annual Historical Simulation")

    # --- 0) First Look metadata (for export & filing) ---
    with st.expander("📌 First Look Metadata", expanded=True):
        unit_name = st.text_input(
            "Unit / Wing / MDS (for export)",
            value="",
            key="annual_firstlook_unit",
            help="Example: 94 AW / C-130H or 301 FW / F-35A"
        )
        run_date = st.date_input(
            "Run date",
            value=None,
            key="annual_firstlook_date",
            help="Date this First Look was generated (used in the export)."
        )

    # --- 1) Upload historical data ---
    uploaded = st.file_uploader("Upload 4-yr roll-up (sheet 'Historical Data Input')", type=["xlsx","xls"])
    if not uploaded:
        st.info("Please upload your Excel file to proceed."); st.stop()
    df_hist = pd.read_excel(uploaded, sheet_name="Historical Data Input") # Excel must be titled "Historical Data Input"
    df_hist.columns = (
        df_hist.columns.str.strip().str.lower().str.replace(" ", "_")
    )
    name_to_num = {name: idx for idx, name in enumerate(calendar.month_name) if name}
    df_hist["month_num"] = (
        df_hist["month"].astype(str).str.strip().str.title().map(name_to_num)
    )

# --- 2) Display & Edit Calculated Monthly Rates from Import ---
    rates_df = calculate_monthly_rates(df_hist)
    
    with st.expander("📊 Historical Monthly Rates (edit as needed)", expanded=True):
        st.caption("⬆️ You may edit the rates below for each month before running the simulation. These edited values will be used for all downstream calculations. The original imported/calculated rates are shown for reference below.")
        # Always-editable grid (Option 1)
        editable_rates = rates_df.copy()
        edited = st.data_editor(
            editable_rates,
            hide_index=True,
            use_container_width=True,
            num_rows="fixed",  # disables adding/removing months
            key="edit_grid_all_rates"
        )
        # Show a reminder/info
        st.info("You may change any monthly rate in the table above. These edits will override the imported historical values for the simulation.")

    with st.expander("See Original Calculated Rates", expanded=False):
        st.dataframe(rates_df, use_container_width=True)

    # Use 'edited' as rates_df for all downstream calculations
    rates_df = edited

    # --- 3) Editable Planning Matrix ---
    st.subheader("📝 FY Planning Inputs (Oct–Sep)")
    months = list(range(10, 13)) + list(range(1, 10))  # Oct–Sep
    month_names = [calendar.month_abbr[m] for m in months]

    default_matrix = pd.DataFrame({
        "Month": month_names,
        "O&M Days": [20] * 12,
        "Additional No-Fly Days": [0] * 12,

        # Planned non-possessed tails by month (Depot / Mods / UPNR)
        "Depot/UPNR Tails": [0] * 12,

        # Degrader bucket (we’ll later split into sched/unsch if desired)
        "Scheduled MX Tails": [0] * 12,

        # NEW: Off-station bins (force-flow)
        "Deployment Tails": [0] * 12,
        "TDY Tails": [0] * 12,
        "TDY Hours per Tail (mo)": [0.0] * 12,

        "Turn Pattern": ["8x6"] * 12,
        "Commit %": [65] * 12,
        "ASD": [2.0] * 12,
    })

    with st.expander("📝 FY Planning Inputs (Oct–Sep)", expanded=True):
        plan_df = st.data_editor(
            default_matrix,
            num_rows="fixed",
            use_container_width=True,
            hide_index=True,
            key="annual_planning_grid"
        )

    preview_df = plan_df[["Month", "O&M Days", "Additional No-Fly Days"]].copy()
    preview_df["Effective O&M Days"] = (
        preview_df["O&M Days"] - preview_df["Additional No-Fly Days"]
    ).clip(lower=0)

    st.caption("Effective monthly fly-day plan after additional no-fly deductions")
    st.dataframe(preview_df, use_container_width=True, hide_index=True)

    with st.expander("📅 Calendar Constraints", expanded=False):
        fiscal_year = st.number_input("Fiscal Year", value=2026, step=1)

        use_federal_holidays = st.checkbox(
            "Apply U.S. federal holidays automatically",
            value=True
        )

        local_no_fly_text = st.text_area(
            "Local / unit no-fly dates (YYYY-MM-DD, comma or newline separated)",
            value="",
            help="Example: 2025-10-13, 2025-11-28, 2025-12-26"
        )
    
    # --- 4) Top-level planning goals ---
    with st.expander("🎯 FY Goals & Assumptions", expanded=True):
        TAI         = st.number_input("TAI (Aircraft Inventory)", value=12, step=1)
        PAI = st.number_input("PAI / PAA (Home-station pool for planning)", value=int(TAI), step=1,
                      help="Use this as the pool BF2 runs against. If unsure, set = assigned home-station PAI/PAA.")
        # enable_bf2 = st.checkbox("Enable Break/Fix v2 (side-by-side)", value=False)
        seed = st.number_input("Monte Carlo seed", value=84, step=1)

        FY_goal     = st.number_input("FY Flying-Hour Goal (hrs)", value=0.0, step=100.0)
        ASD         = st.number_input("Avg Sortie Duration (hrs)", value=2.0, step=0.1)
        
        MC_target   = st.slider(
            "MC-Rate Target (%)", 0, 100, 80,
            help="Goal setter only. Used for comparison vs simulated MC mean by month."
        )

        mc_delta = st.slider(
            "Adjust MC Rate (%)", -10, 10, 0, step=1,
            help=(
                "Applies a proportional adjustment to the imported/calculated MC rate for testing.\n"
                "Example: +5 increases MC by 5% (0.80 → 0.84). This does NOT change the upload; "
                "it only modifies the simulation inputs."
            )
        )

        uncertainty = st.slider(
            "Monthly uncertainty (±%)",
            min_value=0, max_value=20, value=5, step=1,
            help="Random variation applied to AA/MC and execution rates each trial/month."
        ) / 100.0
        
    # --- 4B) Simulation Controls & Inventory Pool (PAI/PAA) ---
    with st.expander("⚙️ Simulation Controls (Advanced)", expanded=True):
        trials = st.number_input("Trials (Monte Carlo)", value=500, min_value=50, max_value=5000, step=50)
        seed = st.number_input("Random Seed", value=84, min_value=0, step=1)
    
        # PAA/PAI pool for *home* flying / break-fix dynamics
        # If you don't know PAI, use PAA; if you don't know either, fall back to TAI inside the engine.
        PAA = st.number_input("PAA (Primary Aircraft Authorized)", value=int(TAI), min_value=1, step=1)
        PAI = st.number_input("PAI (Possessed Aircraft Inventory)", value=int(PAA), min_value=1, step=1)
    
        # Optional annual sortie goal (used for BF2 attempted_sorties_month if you wire it)
        FY_sortie_goal = st.number_input("FY Sortie Goal (optional)", value=0, min_value=0, step=10)
    
        # BF2 toggle (side-by-side)
        enable_bf2 = st.toggle("Enable Break/Fix v2 side-by-side (BF2)", value=False)

    # --- 5) Extract planning inputs as dicts keyed by month_num ---
    om_days = {m: int(plan_df.loc[i, "O&M Days"]) for i, m in enumerate(months)}
    additional_no_fly_days = {
        m: int(plan_df.loc[i, "Additional No-Fly Days"]) for i, m in enumerate(months)
    }
    effective_om_days = {
        m: max(0, om_days[m] - additional_no_fly_days[m]) for m in months
    }
    depot_upnr_tails = {m: int(plan_df.loc[i, "Depot/UPNR Tails"]) for i, m in enumerate(months)}

    planned_degraders = {m: int(plan_df.loc[i, "Scheduled MX Tails"]) for i, m in enumerate(months)}

    deployment_tails = {m: int(plan_df.loc[i, "Deployment Tails"]) for i, m in enumerate(months)}
    tdy_tails = {m: int(plan_df.loc[i, "TDY Tails"]) for i, m in enumerate(months)}
    tdy_hours_per_tail = {m: float(plan_df.loc[i, "TDY Hours per Tail (mo)"]) for i, m in enumerate(months)}

    turn_patterns = {m: str(plan_df.loc[i, "Turn Pattern"]) for i, m in enumerate(months)}
    commit_rates = {m: float(plan_df.loc[i, "Commit %"]) / 100.0 for i, m in enumerate(months)}
    asd_dict = {m: float(plan_df.loc[i, "ASD"]) for i, m in enumerate(months)}

    # --- 6) Run Simulation Button ---
    if st.button("Run Annual Analysis"):
        rates_df_adj = rates_df.copy()
        if mc_delta != 0:
            rates_df_adj["mc_rate"] = (rates_df["mc_rate"] * (1 + mc_delta / 100)).clip(upper=1.0)

        federal_holidays_by_month = {}
        if use_federal_holidays:
            federal_holidays_by_month = build_federal_holidays_by_month(int(fiscal_year))

        local_no_fly_dates = parse_no_fly_dates(local_no_fly_text)
        unit_no_fly_dates_by_month = build_local_no_fly_by_month(local_no_fly_dates)

        if local_no_fly_dates:
            st.caption("Parsed local no-fly dates:")
            st.write(sorted(local_no_fly_dates))

        if federal_holidays_by_month:
            all_holidays = sorted(d for vals in federal_holidays_by_month.values() for d in vals)
            st.caption("Federal holidays applied:")
            st.write(all_holidays)

        # Ensure the simulation knows 'Degraders' are 'Scheduled Maintenance'
        if "degraders" in rates_df_adj.columns and "nmc_sched" not in rates_df_adj.columns:
            rates_df_adj["nmc_sched"] = rates_df_adj["degraders"]

        sim_params = {
            "rates_df": rates_df_adj,
            "TAI": TAI,
            "PAA": PAA,
            "PAI": PAI,

            "om_days": effective_om_days,
            "raw_om_days": om_days,
            "additional_no_fly_days": additional_no_fly_days,
            "effective_om_days": effective_om_days,

            "federal_holidays_by_month": federal_holidays_by_month,
            "unit_no_fly_dates_by_month": unit_no_fly_dates_by_month,

            "planned_degraders": planned_degraders,
            "planned_depot_upnr": depot_upnr_tails,
            "planned_deploy_tails": deployment_tails,
            "planned_tdy_tails": tdy_tails,
            "planned_tdy_hours_per_tail": tdy_hours_per_tail,

            "turn_patterns": turn_patterns,
            "commit_rates": commit_rates,
            "uncertainty": uncertainty,

            "trials": int(trials),
            "seed": int(seed),
            "enable_bf2": bool(enable_bf2),
            "sortie_goal": {m: int(round(FY_sortie_goal / 12.0)) for m in months} if FY_sortie_goal > 0 else {},

            "commit_thresh": 0.80,
        }

        sim = HistoricalAnnualSimulation()
        sim.params = sim_params

        # Execute simulation
        all_trials, summary = sim.simulate(trials=int(sim_params.get("trials", 500)))
        bf2_daily_trace = getattr(sim, "bf2_daily_trace", {})

        # Save results so widget changes do not force the user to rerun
        st.session_state["annual_sim_ran"] = True
        st.session_state["annual_all_trials"] = all_trials
        st.session_state["annual_summary"] = summary
        st.session_state["annual_bf2_daily_trace"] = bf2_daily_trace
        st.session_state["annual_sim_params"] = sim_params
        st.session_state["annual_asd_dict"] = asd_dict
        st.session_state["annual_FY_goal"] = FY_goal
        st.session_state["annual_ASD"] = ASD
        st.session_state["annual_MC_target"] = MC_target
        st.session_state["annual_turn_patterns"] = turn_patterns
        st.session_state["annual_planned_degraders"] = planned_degraders
        st.session_state["annual_depot_upnr_tails"] = depot_upnr_tails
        st.session_state["annual_deployment_tails"] = deployment_tails
        st.session_state["annual_tdy_tails"] = tdy_tails
        st.session_state["annual_tdy_hours_per_tail"] = tdy_hours_per_tail
        st.session_state["annual_om_days"] = om_days
        st.session_state["annual_enable_bf2"] = enable_bf2

    # Rehydrate saved results on rerun so selectors do not wipe the analysis
    if st.session_state.get("annual_sim_ran", False):
        all_trials = st.session_state["annual_all_trials"]
        summary = st.session_state["annual_summary"]
        bf2_daily_trace = st.session_state.get("annual_bf2_daily_trace", {})
        sim_params = st.session_state["annual_sim_params"]
        asd_dict = st.session_state["annual_asd_dict"]
        FY_goal = st.session_state["annual_FY_goal"]
        ASD = st.session_state["annual_ASD"]
        MC_target = st.session_state["annual_MC_target"]
        turn_patterns = st.session_state["annual_turn_patterns"]
        planned_degraders = st.session_state["annual_planned_degraders"]
        depot_upnr_tails = st.session_state["annual_depot_upnr_tails"]
        deployment_tails = st.session_state["annual_deployment_tails"]
        tdy_tails = st.session_state["annual_tdy_tails"]
        tdy_hours_per_tail = st.session_state["annual_tdy_hours_per_tail"]
        om_days = st.session_state["annual_om_days"]
        enable_bf2 = st.session_state.get("annual_enable_bf2", False)

        # --- CORRECTED METRIC CAPTURE ---

        # 1. Calculate Total Hours for EVERY trial (500 totals)
        # We multiply sorties (flown) by ASD to get actual hours
        trial_hour_totals = []
        for trial in all_trials:
            trial_total = 0.0
            for m_result in trial:
                sorties = m_result.get('flown', 0)
                # Use the month-specific ASD we planned earlier
                asd_val = asd_dict.get(m_result['month'], ASD)
                trial_total += (sorties * asd_val)
            trial_hour_totals.append(trial_total)

        # 2. Mean Flown = Average of those 500 totals
        mean_flown = float(np.mean(trial_hour_totals))

        # 3. Probability of Success = % of trials hitting the hour goal
        if len(trial_hour_totals) > 0:
            prob_success = float(np.sum(np.array(trial_hour_totals) >= FY_goal) / len(trial_hour_totals))
        else:
            prob_success = 0.0

        # 4. Status Delta (Shows the gap to the commander)
        gap = mean_flown - FY_goal
        if prob_success >= 0.80:
            status_delta = f"Executable ({gap:+,.0f} hrs)"
        elif prob_success >= 0.50:
            status_delta = f"Risk ({gap:+,.0f} hrs)"
        else:
            status_delta = f"High Risk ({gap:+,.0f} hrs)"

        # Handle summary structure
        # 1. Flatten the summary results into a DataFrame
        main_results = summary[0] if isinstance(summary, list) and isinstance(summary[0], list) else summary
        results_df = pd.DataFrame(main_results)

        # 2. Extract specific Trial 0 for the Maintenance Chart
        if all_trials and len(all_trials) > 0:
            df_maintenance = pd.DataFrame(all_trials[0])
            df_maintenance["month_name"] = [calendar.month_abbr[int(m)] for m in df_maintenance["month"]]
        else:
            df_maintenance = pd.DataFrame()

        # 3. THE BRIDGE: Map Simulation keys to Frontend keys
        # We use a dictionary to check if the column actually exists before renaming
        # --- THE BRIDGE: Map Simulation keys to Frontend keys (summary df) ---
        rename_map = {
            "mc_sim": "mc_rate_mean",          # if summarize emits mc_sim as mean already
            "mc_sim_mean": "mc_rate_mean",     # if summarize emits mc_sim_mean
        }
        results_df.rename(columns={k: v for k, v in rename_map.items() if k in results_df.columns}, inplace=True)
        
        # --- THE BRIDGE: normalize summary column names for the UI ---

        # 1) MC column (engine emits mc_sim; UI expects mc_rate_mean)
        if "mc_rate_mean" not in results_df.columns:
            if "mc_sim" in results_df.columns:
                results_df["mc_rate_mean"] = results_df["mc_sim"]
            elif "mc_sim_mean" in results_df.columns:
                results_df["mc_rate_mean"] = results_df["mc_sim_mean"]
            else:
                results_df["mc_rate_mean"] = 0.0  # last resort fallback
        
        # Optional alias (only if you still reference mc_col elsewhere)
        results_df["mc_col"] = results_df["mc_rate_mean"]
        
        # 2) Flyable column (you now emit avg_flyable directly in _summarize)
        # No rename needed anymore. Just ensure it exists for safety.
        if "avg_flyable" not in results_df.columns:
            # legacy fallback if you ever revert summarize naming
            if "flyable_mean" in results_df.columns:
                results_df["avg_flyable"] = results_df["flyable_mean"]
            elif "flyable_ac" in results_df.columns:
                results_df["avg_flyable"] = results_df["flyable_ac"]
            else:
                results_df["avg_flyable"] = 0.0
        
        # 3) Hours flown (derived)
        if "hours_flown" not in results_df.columns and "flown_mean" in results_df.columns:
            results_df["hours_flown"] = results_df.apply(
                lambda x: x["flown_mean"] * asd_dict.get(x["month"], ASD), axis=1
            )

        # Patch: Ensure months and month names are set
        months_seq = list(range(10, 13)) + list(range(1, 10))
        if "month" not in results_df.columns:
            results_df["month"] = months_seq[:len(results_df)]
        results_df["month_name"] = [calendar.month_abbr[int(m)] for m in results_df["month"]]

        # --- NEW: BF2 O&M / Fly-Day Supportability Summary ---
        if "bf2_effective_om_days_mean" in results_df.columns:

            with st.expander("ℹ️ How to read O&M Day Supportability", expanded=False):
                st.markdown("""
                - **Calendar Fly Days**: Flyable days produced by the calendar logic after removing holidays and local no-fly dates.
                - **Requested O&M Days**: The number of flying days the user planned for the month.
                - **Effective O&M Days**: The smaller of requested O&M days and available calendar fly days.
                - **Utilized Fly Days**: Days where the model actually placed flying attempts.
                - **Fully Supported Days**: Days where the attempted plan was fully executed without daily shortfall.

                **How to interpret:**
                - If **Requested O&M Days > Effective O&M Days**, the month is **calendar-limited**.
                - If **Effective O&M Days > Fully Supported Days**, the month is **supportability-limited** by break/fix, attrition, spare limits, or availability.
                - If **Fully Supported Days** is close to **Effective O&M Days**, the plan is broadly supportable.
                """)

            fy_calendar_fly_days = float(results_df.get("bf2_calendar_fly_days_mean", pd.Series([0]*len(results_df))).sum())
            fy_requested_om_days = float(results_df.get("bf2_requested_om_days_mean", pd.Series([0]*len(results_df))).sum())
            fy_effective_om_days = float(results_df.get("bf2_effective_om_days_mean", pd.Series([0]*len(results_df))).sum())
            fy_utilized_fly_days = float(results_df.get("bf2_fly_days_utilized_mean", pd.Series([0]*len(results_df))).sum())
            fy_fully_supported_days = float(results_df.get("bf2_fly_days_fully_supported_mean", pd.Series([0]*len(results_df))).sum())

            st.subheader("🗓️ O&M Day Supportability")

            o1, o2, o3, o4, o5 = st.columns(5)
            with o1:
                st.metric("FY Calendar Fly Days", f"{fy_calendar_fly_days:.1f}")
            with o2:
                st.metric("FY Requested O&M Days", f"{fy_requested_om_days:.1f}")
            with o3:
                st.metric("FY Effective O&M Days", f"{fy_effective_om_days:.1f}")
            with o4:
                st.metric("FY Utilized Fly Days", f"{fy_utilized_fly_days:.1f}")
            with o5:
                st.metric("FY Fully Supported Days", f"{fy_fully_supported_days:.1f}")

            om_support_df = results_df[[
                "month_name",
                "bf2_calendar_fly_days_mean",
                "bf2_requested_om_days_mean",
                "bf2_effective_om_days_mean",
                "bf2_fly_days_utilized_mean",
                "bf2_fly_days_fully_supported_mean",
            ]].copy()

            om_support_df.columns = [
                "Month",
                "Calendar Fly Days",
                "Requested O&M Days",
                "Effective O&M Days",
                "Utilized Fly Days",
                "Fully Supported Days",
            ]

            st.dataframe(om_support_df, use_container_width=True, hide_index=True)

        # st.write("Bridge check:", results_df.columns.tolist())
        # st.write("mc_rate_mean head:", results_df["mc_rate_mean"].head().tolist())
        # st.write("avg_flyable head:", results_df["avg_flyable"].head().tolist())

        # --- STEP 1: CALCULATE STATUS & BUILD RISK BUBBLES ---

        # A. Calculate the thresholds for the "Commander's Logic"
        worst_idx = results_df['mc_rate_mean'].idxmin()
        worst_month_name = results_df.loc[worst_idx, 'month_name']
        worst_mc_val = results_df.loc[worst_idx, 'mc_rate_mean']
        
        if prob_success >= 0.80:
            status_label, status_col, status_icon = "HEALTHY", "green", "✅"
            status_msg = f"**Plan is **fully executable**. Fleet health remains stable."
        elif prob_success >= 0.50:
            status_label, status_col, status_icon = "CAUTION", "orange", "⚠️"
            status_msg = f"**Executable with risk.** Critical constraints in {worst_month_name} ({worst_mc_val:.1%} MC)."
        else:
            status_label, status_col, status_icon = "CRITICAL", "red", "🚨"
            status_msg = f"**Plan unsupportable.** High risk of fleet grounding in {worst_month_name}."
        
        # B. Build the Bubble Chart with matching colors
        risk_colors = []
        for mc in results_df["mc_col"]:
            if mc >= 0.80: risk_colors.append("#2ecc71") # Green
            elif mc >= 0.50: risk_colors.append("#f39c12") # Orange
            else: risk_colors.append("#e74c3c") # Red
        
        fig_risk_bubbles = go.Figure()
        fig_risk_bubbles.add_trace(go.Scatter(
            x=results_df["month_name"],
            y=results_df["mc_col"],
            mode='markers+text',
            text=[f"{val:.0%}" for val in results_df["mc_col"]],
            textposition="top center",
            marker=dict(size=40, color=risk_colors, opacity=0.9, line=dict(color='black', width=2))
        ))
        
        fig_risk_bubbles.update_layout(
            title="<b>Monthly Fleet Risk Matrix</b>",
            yaxis=dict(title="MC Rate", tickformat=".0%", range=[0.4, 1.0]),
            height=400,
            margin=dict(l=20, r=20, t=50, b=20),
            showlegend=False
        )
        # Card patch 1 ends
         
        # --- BUILD THE MAINTENANCE SATURATION CHART (fig_mx) ---
        import plotly.graph_objects as go
        
        if {"nmc_sched_mean", "nmc_unsch_mean"}.issubset(results_df.columns):
            fig_mx = go.Figure()
        
            fig_mx.add_trace(go.Bar(
                x=results_df["month_name"],
                y=results_df["nmc_sched_mean"],
                name="Scheduled (Avg)",
                marker_color='#3498db',
                hovertemplate='%{y:.1f} AC'
            ))
        
            fig_mx.add_trace(go.Bar(
                x=results_df["month_name"],
                y=results_df["nmc_unsch_mean"],
                name="Unscheduled (Avg)",
                marker_color='#e67e22',
                hovertemplate='%{y:.1f} AC'
            ))
        
            fig_mx.update_layout(
                title="<b>Fleet Maintenance Saturation</b> (Avg of Trials)",
                barmode='stack',
                xaxis_title="Month",
                yaxis_title="Avg Aircraft Offline",
                height=400,
                margin=dict(l=20, r=20, t=50, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                hovermode="x unified"
            )
            st.plotly_chart(fig_mx, use_container_width=True, key="Saturation Chart")
        else:
            st.warning("Maintenance saturation columns missing (nmc_sched_mean / nmc_unsch_mean). Check _summarize() output.")

         # --- STEP 2: DISPLAY THE BRIEFING CARD ---
        st.markdown("---")
        st.header("⚡ Commander's Briefing Card")

        # Use a container to box the summary so it stands out
        with st.container(border=True):
            # Header showing the Stoplight Status
            status_map = {"green": "success", "orange": "warning", "red": "error"}
            st.subheader("Current Fleet Readiness")
            getattr(st, status_map.get(status_col, "info"))(f"{status_icon} {status_label}")

            # 4-Column Metric Row
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric("Prob. of Success", f"{prob_success:.1%}", delta=status_delta)
            with c2:
                st.metric("Mean Hours", f"{mean_flown:,.0f}", delta=f"{mean_flown - FY_goal:,.0f} vs Goal")
            with c3:
                st.metric("Avg Fleet MC", f"{results_df['mc_rate_mean'].mean():.1%}")
            with c4:
                st.metric("Worst Month", worst_month_name, help=f"Lowest MC recorded: {worst_mc_val:.1%}")

            # Actionable Insight Box
            st.info(f"**COMMANDER'S ACTION:** {status_msg}")
        
            # Visuals Row: Risk Matrix & Maintenance Saturation
            v1, v2 = st.columns(2)
            with v1:
                # Displays the Bubble Chart we prepped in Step 1
                st.plotly_chart(fig_risk_bubbles, use_container_width=True, key="Bubble Chart")
            with v2:
                # Displays the Maintenance Saturation Chart
                if 'fig_mx' in locals():
                    st.plotly_chart(fig_mx, use_container_width=True,key="Saturation")
                else:
                    st.warning("Maintenance Detail Chart not found in memory.")
        
        st.markdown("---")
         
        # --- MC Target vs Sim (display-only) ---
        st.subheader("🎯 MC Target vs Simulated MC")
        
        import plotly.graph_objects as go
        mc_target = float(MC_target) / 100.0
        
        # --- Safe MC column selection (prevents UI crashes) ---
        if "mc_rate_mean" in results_df.columns:
            mc_col = "mc_rate_mean"
        elif "mc_sim_mean" in results_df.columns:
            mc_col = "mc_sim_mean"
        elif "mc_sim" in results_df.columns:
            mc_col = "mc_sim"
        else:
            mc_col = None
        
        if mc_col:
            results_df["mc_gap_to_target"] = results_df[mc_col] - mc_target

            months_below = int((results_df["mc_gap_to_target"] < 0).sum())
            worst_gap = float(results_df["mc_gap_to_target"].min())

            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("MC Target", f"{mc_target:.0%}")
            with c2:
                st.metric("Months below target", f"{months_below}/12")
            with c3:
                st.metric("Worst gap", f"{worst_gap:+.1%}")

            fig_mc = go.Figure()
            fig_mc.add_trace(go.Scatter(
                x=results_df["month_name"], y=results_df["mc_col"],
                mode="lines+markers", name="Simulated MC (mean)"
            ))

            if "mc_hist" in results_df.columns and results_df["mc_hist"].notna().any():
                fig_mc.add_trace(go.Scatter(
                    x=results_df["month_name"], y=results_df["mc_hist"],
                    mode="lines+markers", name="Historical MC (from upload)"
                ))
        
            fig_mc.add_hline(
                y=mc_target, line_dash="dash",
                annotation_text="MC Target", annotation_position="top left"
            )
            fig_mc.update_layout(
                yaxis_tickformat=".0%", yaxis_title="MC Rate",
                xaxis_title="Month", title="Simulated MC vs Historical MC"
            )
            st.plotly_chart(fig_mc, use_container_width=True)
        else:
            st.error("Error: Simulation did not return 'mc_rate_mean'. Check class mapping.")

        with st.expander("⚠️ Alerts & Warnings", expanded=False):
            st.caption(
                "This panel separates **structure risk** (tails removed from home) from **performance risk** (MC/execution). "
                "Supply here follows the sim output: **flyable_mean** and **commit_pct_mean**."
            )
        
            # Safety: ensure results_df exists and has month as int
            if "month" not in results_df.columns:
                st.warning("No 'month' column found in results_df. Check summary output from historical_annual._summarize().")
            else:
                df_lookup = results_df.copy()
                df_lookup["month"] = df_lookup["month"].astype(int)
        
                PAA = int(sim_params.get("PAA") or sim_params.get("PAI") or TAI)
        
                for m in months:
                    m_int = int(m)
        
                    row = df_lookup[df_lookup["month"] == m_int]
                    if row.empty:
                        st.info(f"{calendar.month_abbr[m_int]}: No simulation summary row found.")
                        continue
                    row = row.iloc[0]
        
                    # --- Planned structure inputs (context) ---
                    degr   = int(planned_degraders.get(m_int, 0))       # scheduled mx tails at home
                    depot  = int(depot_upnr_tails.get(m_int, 0))        # depot / UPNR
                    deploy = int(deployment_tails.get(m_int, 0))        # off-station
                    tdy    = int(tdy_tails.get(m_int, 0))               # off-station
        
                    home_possessed = max(0, PAA - depot - deploy - tdy)
                    hangar_sched   = max(0, degr)
        
                    # --- Plan requirement ---
                    pattern_str = str(turn_patterns.get(m_int, "0"))
                    try:
                        first_go = int(pattern_str.split("x")[0]) if "x" in pattern_str else int(pattern_str)
                    except ValueError:
                        first_go = 0
        
                    days = int(om_days.get(m_int, 0))
        
                    # --- Use SIM outputs (not UI recompute) ---
                    flyable_mean = float(row.get("flyable_mean", row.get("avg_flyable", 0.0)))
                    commit_mean  = float(row.get("commit_pct_mean", 0.0))
                    nmc_sched_m  = float(row.get("nmc_sched_mean", 0.0))
                    nmc_unsch_m  = float(row.get("nmc_unsch_mean", 0.0))
        
                    # Optional: show sim MC too if present
                    mc_mean = float(row.get("mc_rate_mean", row.get("mc_sim", 0.0)))
        
                    # --- Derived alert logic ---
                    structure_limited = (home_possessed < first_go) if first_go > 0 else False
                    rate_limited = (home_possessed >= first_go and flyable_mean < first_go) if first_go > 0 else False
        
                    status_text = (
                        f"**{calendar.month_abbr[m_int]}** — "
                        f"{home_possessed} PAA-home | "
                        f"SchedMx {hangar_sched} | "
                        f"SIM MC {mc_mean:.1%} → {flyable_mean:.1f} flyable | "
                        f"First-go {first_go} | "
                        f"SIM Commit {commit_mean:.1f}% | "
                        f"NMC (S/U) {nmc_sched_m:.1f}/{nmc_unsch_m:.1f}"
                    )
        
                    if first_go == 0 or days == 0:
                        st.info(f"{status_text} | No flying scheduled.")
                        continue
        
                    if home_possessed <= 0:
                        st.error(f"❌ {calendar.month_abbr[m_int]}: STRUCTURE-LIMITED — All tails are off-station/depot.")
                    elif structure_limited:
                        st.error(
                            f"❌ {calendar.month_abbr[m_int]}: STRUCTURE-LIMITED — "
                            f"PAA-home ({home_possessed}) cannot support first-go ({first_go}) even at 100% MC."
                        )
                    elif rate_limited:
                        st.warning(
                            f"⚠️ {calendar.month_abbr[m_int]}: RATE-LIMITED — "
                            f"Sim flyable_mean ({flyable_mean:.1f}) < first-go ({first_go})."
                        )
                    elif commit_mean > 80:
                        st.warning(
                            f"⚠️ {calendar.month_abbr[m_int]}: HIGH COMMIT — "
                            f"Sim commit_pct_mean {commit_mean:.1f}%."
                        )
                    else:
                        st.success(f"✅ {calendar.month_abbr[m_int]}: Healthy — Sim commit {commit_mean:.1f}%.")

        # 7b) Probability of Meeting Flying Hour Goal ---
        st.subheader("🎯 Probability of Meeting Flying Hour Goal")
        
        all_hours_flown = []
        
        # We need the tail counts and hours per tail to calculate the total off-station contribution
        # tdy_tails: {month_num: count}, tdy_hours_per_tail: {month_num: hours_per_tail}
        
        for trial in all_trials:
            trial_total_hours = 0.0
            for m_result in trial:
                m_num = m_result["month"]
                
                # 1. Home Station Hours: (Simulated Flown Sorties * ASD)
                # Use the trial-specific 'flown' if available, else fall back to mean
                flown_sorties = float(m_result.get("flown", 0))
                asd_val = asd_dict.get(m_num, ASD)
                home_hours = flown_sorties * asd_val
                
                # 2. TDY/Off-Station Hours: (Number of Tails * Hours per Tail)
                num_tdy_tails = tdy_tails.get(m_num, 0)
                hrs_per_tdy_tail = tdy_hours_per_tail.get(m_num, 0.0)
                offstation_hours = num_tdy_tails * hrs_per_tdy_tail
                
                trial_total_hours += (home_hours + offstation_hours)

            all_hours_flown.append(trial_total_hours)

        # Statistics
        mean_flown = np.mean(all_hours_flown)
        std_flown = np.std(all_hours_flown)
        n_success = sum(h >= FY_goal for h in all_hours_flown)
        prob_success = n_success / len(all_hours_flown) if all_hours_flown else 0.0

        # Metrics display
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Probability of Goal", f"{prob_success:.1%}")
        with c2:
            st.metric("Mean Annual Hours", f"{mean_flown:,.0f}")
        with c3:
            st.metric("Goal Shortfall", f"{min(0, mean_flown - FY_goal):,.0f}")

        if prob_success < 0.5:
            st.warning(f"⚠️ High Risk: There is only a {prob_success:.1%} chance of hitting the {FY_goal:,.0f} hour goal based on current historical rates and planning bins.")
        else:
            st.success(f"✅ Goal Attainable: Simulation suggests a {prob_success:.1%} confidence level.")

        # Distribution Plot
        import plotly.graph_objects as go
        fig_prob = go.Figure()
        fig_prob.add_trace(go.Histogram(
            x=all_hours_flown, 
            nbinsx=40, 
            name="Simulated Trials",
            marker_color='#636EFA',
            opacity=0.75
        ))
        
        # Add Goal Line
        fig_prob.add_vline(x=FY_goal, line_color="red", line_dash="dash", 
                          annotation_text=f"FY Goal: {FY_goal:,.0f}", 
                          annotation_position="top right")
        
        fig_prob.update_layout(
            xaxis_title="Total FY Flying Hours",
            yaxis_title="Trial Frequency",
            title="Monte Carlo Distribution of Annual Flying Hours",
            bargap=0.05
        )
        st.plotly_chart(fig_prob, use_container_width=True, key="annual_prob_hist")

        # --- 8) Visuals for Scheduled/Flown Sorties and Hours ---
        st.subheader("📈 Sorties Scheduled vs Flown")
        
        # Ensure we use the bridged column names
        sched_col = "scheduled_mean"
        flown_col = "flown_mean"

        fig1 = go.Figure()
        fig1.add_trace(go.Bar(x=results_df["month_name"], y=results_df[sched_col], name="Scheduled"))
        fig1.add_trace(go.Bar(x=results_df["month_name"], y=results_df[flown_col], name="Flown"))
        fig1.update_layout(barmode="group", yaxis_title="Sorties", hovermode="x unified")
        st.plotly_chart(fig1, use_container_width=True, key="annual_sorties_sched_vs_flown")

        st.subheader("📈 Total Hours (Home + Off-station)")
        
        # We use the hours_flown we calculated in the Probability section which includes TDY
        # If you want to show Scheduled Hours vs Actual Flown:
        hours_sched = results_df[sched_col] * [asd_dict.get(m, ASD) for m in results_df["month"]]

        fig2 = go.Figure()
        fig2.add_trace(go.Bar(x=results_df["month_name"], y=hours_sched, name="Home Hours Scheduled"))
        fig2.add_trace(go.Bar(x=results_df["month_name"], y=results_df["hours_flown"], name="Total Hours Flown (Inc. TDY)"))
        fig2.update_layout(barmode="group", yaxis_title="Hours", hovermode="x unified")
        st.plotly_chart(fig2, use_container_width=True, key="annual_hours_sched_vs_flown")

        # --- NEW SECTION: Maintenance Recovery Visualization (TRUE AVERAGES) ---
        st.subheader("🛠️ Maintenance Recovery & Fix Cycle")
        
        # We use results_df because it contains the means we just added to _summarize
        if "fixes_8hr_mean" in results_df.columns:
            fig_mx = go.Figure()
            
            fig_mx.add_trace(go.Bar(name='8hr Fix', x=results_df['month_name'], y=results_df['fixes_8hr_mean'], marker_color='#2ecc71'))
            fig_mx.add_trace(go.Bar(name='12hr Fix', x=results_df['month_name'], y=results_df['fixes_12hr_mean'], marker_color='#f1c40f'))
            fig_mx.add_trace(go.Bar(name='24hr Fix', x=results_df['month_name'], y=results_df['fixes_24hr_mean'], marker_color='#e67e22'))
            fig_mx.add_trace(go.Bar(name='Long Fix', x=results_df['month_name'], y=results_df['long_fixes_mean'], marker_color='#e74c3c'))

            fig_mx.update_layout(
                barmode='stack', 
                title="Monthly Aircraft Fix Distribution (Avg of 500 Trials)",
                yaxis_title="Avg Number of Aircraft",
                hovermode="x unified"
            )
            st.plotly_chart(fig_mx, use_container_width=True, key="annual_bf1_fix_cycle")
            
            # Use the mean load pct we added
            avg_load = results_df['hangar_load_pct_mean'].mean()
            st.info(f"💡 **Insight:** Across all simulations, your hangar load averages **{avg_load:.1f}%**.")
        else:
            st.warning("Maintenance fix data (8/12/24hr) not found in simulation output. Check historical_annual.py exports.")

        # --- NEW SECTION: FLEET INVENTORY SAND CHART ---
        st.subheader("📊 Fleet Inventory & Commit Risk")
        
        # --- 1. PRE-CALCULATE (Individual Categories) ---
        # Debugging: Show the actual columns available
        # st.write("Available columns:", results_df.columns.tolist())
        
        # if "avg_flyable" in results_df.columns:
        #     flyable_ac = results_df["avg_flyable"]
        # else:
        #     st.error("Column 'avg_flyable' not found! Check summarize + rename_map.")
        #     flyable_ac = 0.0
            
        flyable_ac = results_df['avg_flyable']
        nmc_sched  = results_df['nmc_sched_mean']
        
        # Pull the specific means we added to _summarize
        depot_tails   = results_df.get('depot_mean', pd.Series([0.0]*len(results_df)))
        deploy_tails  = results_df.get('deployment_mean', pd.Series([0.0]*len(results_df)))
        tdy_tails     = results_df.get('tdy_mean', pd.Series([0.0]*len(results_df)))

        # DYNAMIC REMAINDER
        # This math now explicitly subtracts every single known category from TAI
        PAA = int(sim_params.get("PAA") or sim_params.get("PAI") or TAI)
        nmc_unsch = PAA - (flyable_ac + nmc_sched + depot_tails + deploy_tails + tdy_tails)

        # --- 2. BUILD THE FIGURE (Explicit Layers) ---
        fig_sand = go.Figure()

        # Foundation: Flyable
        fig_sand.add_trace(go.Bar(name='Flyable (MC)', x=results_df['month_name'], y=list(flyable_ac), marker_color='#2ecc71'))
        
        # The 'Broken' Remainder
        fig_sand.add_trace(go.Bar(name='Unscheduled MX', x=results_df['month_name'], y=list(nmc_unsch), marker_color='#e67e22'))
        
        # Planned Maintenance
        fig_sand.add_trace(go.Bar(name='Scheduled MX', x=results_df['month_name'], y=list(nmc_sched), marker_color='#3498db'))
        
        # --- THE OFF-STATION SPLIT (Ensures Depot is visible) ---
        fig_sand.add_trace(go.Bar(name='Deployment', x=results_df['month_name'], y=list(deploy_tails), marker_color='#9b59b6'))
        fig_sand.add_trace(go.Bar(name='TDY', x=results_df['month_name'], y=list(tdy_tails), marker_color='#8e44ad'))
        fig_sand.add_trace(go.Bar(name='Depot / UPNR', x=results_df['month_name'], y=list(depot_tails), marker_color='#95a5a6'))

        # 3. OVERLAY COMMIT LINE (Secondary Axis)
        fig_sand.add_trace(go.Scatter(
            name='Commit Rate (%)', 
            x=results_df['month_name'], 
            y=results_df['commit_pct_mean'],
            yaxis='y2', 
            line=dict(color='#f1c40f', width=4, dash='dot'),
            hovertemplate='%{y:.1f}%'
        ))
        
        # 4. LAYOUT & THRESHOLD
        fig_sand.update_layout(
            barmode='stack',
            title=f"Total Fleet Inventory Allocation (Home Pool: {PAA})",
            yaxis=dict(title="Number of Aircraft", range=[0, PAA], fixedrange=True),
            yaxis2=dict(
                title="Commit Rate (%)",
                overlaying='y',
                side='right',
                range=[0, 105], # Room for the label
                showgrid=False
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            hovermode="x unified"
        )

        # Add Risk Threshold Line (Connected to the secondary % axis)
        fig_sand.add_hline(
            y=MC_target, 
            line_dash="dot",
            line_color="red",
            annotation_text=f"Risk Threshold ({MC_target}%)",
            annotation_position="top right",
            yref="y2" 
        )
        st.plotly_chart(fig_sand, use_container_width=True, key="fig_sand")

        bf2_cols = [c for c in results_df.columns if c.startswith("bf2_")]
        if bf2_cols:
            st.caption("Break/Fix v2 (side-by-side):")
            b1, b2, b3, b4 = st.columns(4)
            with b1:
                st.metric("BF2 Peak Unsched Down", f"{results_df.get('bf2_peak_unsched_down_mean', pd.Series([0])).mean():.1f}")
            with b2:
                st.metric("BF2 Shortfall Days", f"{results_df.get('bf2_shortfall_days_mean', pd.Series([0])).mean():.1f}")
            with b3:
                st.metric("BF2 Spares Reserved", f"{results_df.get('bf2_spares_reserved_mean', pd.Series([0])).mean():.1f}")
            with b4:
                st.metric("BF2 GA Not Spared", f"{results_df.get('bf2_ga_not_spared_mean', pd.Series([0])).mean():.1f}")

        st.subheader("🧪 Break/Fix v2 — Recovery Gates (Avg of Trials)")

        bf2_gate_cols = [
            "bf2_gate_1d_mean",
            "bf2_gate_2d_mean",
            "bf2_gate_3d_mean",
            "bf2_gate_long_mean",
        ]
        
        # st.subheader("🧪 Break/Fix v2 — Recovery Gates (Avg of Trials)")
        
        bf2_gate_cols = ["bf2_gate_1d_mean","bf2_gate_2d_mean","bf2_gate_3d_mean","bf2_gate_long_mean"]
        if all(c in results_df.columns for c in bf2_gate_cols):
            fig_bf2_gates = go.Figure()
            fig_bf2_gates.add_trace(go.Bar(name="1-Day Gate", x=results_df["month_name"], y=results_df["bf2_gate_1d_mean"]))
            fig_bf2_gates.add_trace(go.Bar(name="2-Day Gate", x=results_df["month_name"], y=results_df["bf2_gate_2d_mean"]))
            fig_bf2_gates.add_trace(go.Bar(name="3-Day Gate", x=results_df["month_name"], y=results_df["bf2_gate_3d_mean"]))
            fig_bf2_gates.add_trace(go.Bar(name="Long Gate",  x=results_df["month_name"], y=results_df["bf2_gate_long_mean"]))
            fig_bf2_gates.update_layout(barmode="stack", title="BF2 Maintenance Flow (Recovered by Gate)",
                                        yaxis_title="Avg Aircraft Events", hovermode="x unified", height=420)
            st.plotly_chart(fig_bf2_gates, use_container_width=True, key="annual_bf2_gates")
        else:
            st.caption("BF2 gates not found (confirm ENABLE_BF2=True and _summarize emits bf2_gate_*_mean).")

        st.subheader("🛟 Break/Fix v2 — Spare & Shortfall Signals")

        bf2_kpis = [
            "bf2_spares_reserved_mean",
            "bf2_shortfall_days_mean",
            "bf2_peak_unsched_down_mean",
        ]
        
        if all(c in results_df.columns for c in bf2_kpis):
            k1, k2, k3 = st.columns(3)
            with k1:
                st.metric("Avg Spares Reserved (mo)", f"{results_df['bf2_spares_reserved_mean'].mean():.1f}")
            with k2:
                st.metric("Avg Shortfall Days (mo)", f"{results_df['bf2_shortfall_days_mean'].mean():.1f}")
            with k3:
                st.metric("Peak Unsch Down (mo)", f"{results_df['bf2_peak_unsched_down_mean'].max():.1f}")
        else:
            st.info("BF2 KPI columns not found. Ensure ENABLE_BF2=True and summarize emits *_mean.")
        
        if enable_bf2 and bf2_daily_trace:
            st.subheader("📆 Break/Fix v2 — Daily Trace (Trial 1)")

            trace_month_options = [m for m in months if m in bf2_daily_trace]

            if trace_month_options:
                selected_trace_month = st.selectbox(
                    "Select month to inspect",
                    options=trace_month_options,
                    format_func=lambda x: calendar.month_abbr[int(x)],
                    key="bf2_daily_trace_month"
                )

                df_trace = bf2_daily_trace.get(selected_trace_month, pd.DataFrame()).copy()

                if not df_trace.empty:
                    trace_cols = [
                        "calendar_date",
                        "day_name",
                        "is_fly_day",
                        "wip_start",
                        "returns_out",
                        "unsched_down_used",
                        "avail",
                        "commit_today",
                        "spares_reserved_today",
                        "flyers_today",
                        "planned_attempt_today",
                        "attempted_today",
                        "ga_total",
                        "ga_spared",
                        "ga_not_spared",
                        "launches",
                        "executed_today",
                        "breaks_in",
                        "gate_1d",
                        "gate_2d",
                        "gate_3d",
                        "gate_long",
                        "wip_end",
                        "shortfall_flag",
                        "ledger_ok",
                    ]

                    trace_cols = [c for c in trace_cols if c in df_trace.columns]

                    st.caption(
                        "This trace shows the day-by-day BF2 flow for Trial 1 only. "
                        "Use it to validate how breaks entered the pipeline, moved through fix gates, "
                        "and affected daily supportability."
                    )

                    st.dataframe(
                        df_trace[trace_cols],
                        use_container_width=True,
                        hide_index=True
                    )
                else:
                    st.info("No daily BF2 trace found for the selected month.")
            else:
                st.info("No BF2 trace months available.")

# --- 9) Downloadable Table ---
        st.subheader("📋 Detailed Results Table")
        
        # Specified column order (Matches simulation output + Bridge)
        csv_columns = [
            "month", "month_name",
            "scheduled_mean",
            "flown_mean",
            "hours_flown",
            "asd_mean",
            "mc_rate_mean",
            "mc_gap_to_target",
            "execution_rate_mean",
            "avg_flyable",
            "overcommit_risk",
            "break_rate_mean",
            "gab_rate_mean",
            "bf2_spares_reserved_mean",
            "bf2_spare_shortfall_events_mean",
            "bf2_ga_not_spared_mean",
        ]

        # Final check for mc_gap (redundancy for safety)
        if "mc_rate_mean" in results_df.columns:
            results_df["mc_gap_to_target"] = results_df["mc_col"] - mc_target

        # Create the display copy
        results_df_totals = results_df[[c for c in csv_columns if c in results_df.columns]].copy()

        # Build the totals row safely
        numeric_cols = ["scheduled_mean", "flown_mean", "hours_flown"]
        total_row = {col: results_df[col].sum() for col in numeric_cols if col in results_df.columns}
        total_row["month_name"] = "TOTAL FY"
        total_row["month"] = 99 # Sort helper

        # Append the total row
        results_df_totals = pd.concat([
            results_df_totals,
            pd.DataFrame([total_row])
        ], ignore_index=True)

        # Add Metadata
        unit_safe = (unit_name or "Unknown_Unit").strip()
        run_date_safe = str(run_date) if run_date else "No_Date"

        results_df_totals.insert(0, "unit", unit_safe)
        results_df_totals.insert(1, "run_date", run_date_safe)
        results_df_totals.insert(2, "FY_goal_hours", float(FY_goal))

        # Show table
        st.dataframe(results_df_totals.style.format({
            "mc_rate_mean": "{:.1%}",
            "mc_gap_to_target": "{:+.1%}",
            "execution_rate_mean": "{:.1%}",
            "hours_flown": "{:.1f}",
            "avg_flyable": "{:.1f}"
        }, na_rep="-"), use_container_width=True)

        # Download as CSV
        csv_buf = results_df_totals.to_csv(index=False).encode("utf-8")
        safe_unit = unit_safe.replace("/", "-").replace(" ", "_")
        file_name = f"FirstLook_{safe_unit}_{run_date_safe}.csv"
        
        st.download_button(
            "📥 Download Detailed Results CSV",
            csv_buf,
            file_name=file_name,
            mime="text/csv"
        )

# ─── RIM / NORTH STAR ANALYSIS (BETA) ────────────────────────────────

elif sim_choice == "RIM / North Star Analysis (beta)":
    from simulations.rim_requirements import compute_crew_aircraft_requirement
    import plotly.graph_objects as go

    # --- 0. DEFAULTS & SETUP ---
    RIM_DEFAULTS = {
        "tai": 18, "pai": 16, "depot": 1, "upnr": 1,
        "nmc_m": 2, "nmc_s": 1, "nmc_b": 0, "deployed": 0
    }

    st.header("⭐ RIM / North Star Analysis (beta)")
    st.markdown("Estimate the aircraft required to meet your crew flying requirements based on fleet structure.")

    # ==========================================
    # 1. INPUTS: UPDATED FOR PRECISION
    # ==========================================
    with st.expander("✈️ Step 1: Fleet Inventory & Operational holds", expanded=True):
        st.markdown("##### 1. Base Inventory")
        inv_c1, inv_c2, inv_c3, inv_c4 = st.columns(4)
        with inv_c1:
            rim_tai = st.number_input("TAI", value=18, key="rim_tai")
        with inv_c2:
            rim_pai = st.number_input("PAI", value=16, key="rim_pai")
        with inv_c3:
            rim_depot = st.number_input("Depot (PDM/Mods)", value=1, key="rim_depot")
        with inv_c4:
            rim_upnr = st.number_input("UPNR (Reserve)", value=1, key="rim_upnr")

        st.markdown("##### 2. Operational Holds")
        op_c1, op_c2, op_c3, op_c4 = st.columns(4)
        with op_c1:
            op_alert = st.number_input("Alert", value=0, key="rim_op_alert")
        with op_c2:
            op_spares = st.number_input("Spares", value=0, key="rim_op_spares")
        with op_c3:
            op_emerging = st.number_input("Emerging Req (Contg)", value=0, key="rim_op_contg")
        with op_c4:
            op_trainers = st.number_input("Gnd/Sim", value=0, key="rim_op_trainers")

        st.markdown("##### 3. Maintenance & Location Degraders")
        deg_c1, deg_c2, deg_c3, deg_c4 = st.columns(4)
        with deg_c1:
            rim_nmc_sched = st.number_input("NMC Scheduled (Phase)", value=1, key="rim_nmc_s")
        with deg_c2:
            rim_nmc_unsch = st.number_input("NMC Unscheduled (Broken)", value=2, key="rim_nmc_u")
        with deg_c3:
            rim_deployed = st.number_input("Deployed Away", value=0, key="rim_deployed")
        with deg_c4:
            rim_nmc_fly = st.number_input("NMC Flyable (Red Headroom)", value=0, key="rim_nmc_fly_beta")

    # ==========================================
    # MATH: FIXING THE NAMEERROR & HANDSHAKE
    # ==========================================
    # 1. Standardize names for the 1200 lines below
    rim_nmc_total = rim_nmc_sched + rim_nmc_unsch # This fixes your NameError
    nmc_total = rim_nmc_total                     # Safety double-assignment
    
    nonposs = rim_depot + rim_upnr
    possessed = max(rim_tai - nonposs, 0)
    rim_bai = max(rim_tai - rim_pai, 0)

    # 2. Availability Logic
    ep = max(possessed - nmc_total, 0)
    ep_home = max(ep - rim_deployed, 0)

    # Combined operational holds (Taxes)
    op_noncrew_total = op_alert + op_spares + op_emerging + op_trainers
    avail_legacy = max(ep_home - op_noncrew_total, 0)
    avail_eff = avail_legacy + rim_nmc_fly

    # ==========================================
    # QUICK METRICS (The "So What?")
    # ==========================================
    st.markdown("### 📈 Fleet Status Summary")
    m1, m2, m3, m4 = st.columns(4)

    # Metric 1: TAI & BAI
    m1.metric("TAI", f"{rim_tai}", f"{rim_bai} BAI Cushion", delta_color="normal")

    # Metric 2: Possessed (Home + Deployed)
    m2.metric("Possessed", f"{possessed}", delta=f"-{nonposs} Non-Poss")

    # Metric 3: Effective Possessed (Home Station Ready)
    m3.metric("EP (Home)", f"{ep_home}", delta=f"-{nmc_total} NMC")

    # Metric 4: Final Availability for Crew Schedule
    m4.metric("Avail for Crews", f"{avail_eff}", delta=f"+{rim_nmc_fly} NMC-Fly" if rim_nmc_fly > 0 else None)

    # ==========================================
    # VISUALIZATION: THE COMMANDER'S WATERFALL
    # ==========================================
    st.markdown("### 📊 Fleet Availability Cascade")

    # Construct the Waterfall categories
    fig_waterfall = go.Figure(go.Waterfall(
        name = "Fleet Flow", orientation = "v", 
        measure = ["absolute", "relative", "total", "relative", "relative", "relative", "relative", "relative", "total"],
        x = ["PAI (Base)", "BAI (Sustainment)", "TAI Total", "Non-Possessed", "Deployed", "NMC Scheduled", "NMC Unscheduled", "Ops Holds", "Available"],
        textposition = "outside",
        text = [str(rim_pai), f"+{rim_bai}", str(rim_tai), f"-{nonposs}", f"-{rim_deployed}", f"-{rim_nmc_sched}", f"-{rim_nmc_unsch}", f"-{op_noncrew_total}", str(avail_legacy)],
        y = [rim_pai, rim_bai, 0, -nonposs, -rim_deployed, -rim_nmc_sched, -rim_nmc_unsch, -op_noncrew_total, 0],
        connector = {"line":{"color":"rgb(63, 63, 63)"}},
        decreasing = {"marker":{"color":"#e74c3c"}}, 
        increasing = {"marker":{"color":"#3498db"}}, 
        totals = {"marker":{"color":"#2ecc71"}}      
    ))

    # Add the "NMC Flyable" risk-based headroom as a ghost bar/overlay
    if rim_nmc_fly > 0:
        fig_waterfall.add_trace(go.Bar(
            x=["Available"],
            y=[rim_nmc_fly],
            name="NMC Flyable Headroom",
            marker_color='rgba(231, 76, 60, 0.5)', # Faded red
            text=[f"+{rim_nmc_fly} Flyable"],
            textposition='inside'
        ))

    fig_waterfall.update_layout(
        title="Inventory Flow: From Resourced PAI to Mission Available",
        height=450, 
        barmode='stack', # Allows the NMC Flyable to stack on top of 'Available'
        showlegend=False
    )

    st.plotly_chart(fig_waterfall, use_container_width=True)

    # Detailed Explanatory Remarks (Hidden by default)
    with st.expander("Show detailed structure math"):
        st.markdown(
            f"""
            **Structure Snapshot:**
            * **TAI:** {rim_tai}
            * **Non-Possessed:** {nonposs} (Depot + UPNR)
            * **Possessed:** {possessed}
            
            **Availability Logic:**
            1. Start with **Possessed** ({possessed})
            2. Subtract **Broken** (-{rim_nmc_total}) → **EP** ({ep})
            3. Subtract **Deployed** (-{rim_deployed}) → **EP Home** ({ep_home})
            4. Subtract **Ops Holds** (-{op_noncrew_total}) (Spares, Alert, etc.)
            5. **Result:** {avail_legacy} tails available for crew scheduling.
            
            *Note: You have {rim_nmc_fly} 'NMC Flyable' tails. These add scheduling headroom, bringing effective availability to **{avail_eff}**.*
            """
        )

    # ==========================================
    # 2) Crew-Based Demand Engine
    # ==========================================
    st.subheader("👨‍✈️ Step 2: Crew-Based Requirement (RIM)")

    # --- GLOBAL PLANNING FACTORS (Always Visible) ---
    st.markdown("##### ⚙️ Global Planning Factors")
    f1, f2, f3 = st.columns(3)
    with f1:
        om_days = st.number_input("O&M Days / Month", value=20, min_value=1, key="rim_om_days_beta")
    with f2:
        attr_rate = st.slider("Sortie Attrition %", 0, 50, 20, key="rim_attr_rate_beta") / 100.0
    with f3:
        turn_factor = st.number_input("Turn Factor (TF)", value=1.0, step=0.05, min_value=0.1, key="rim_tf_manual_beta")

    st.markdown("---")
    demand_mode = st.radio(
        "Select Requirement Model",
        ["CAF (Crew Ratio + Overhead)", "MAF (Hours + Overhead)", "NS Trg (Training Production)"],
        horizontal=True, key="rim_demand_mode_beta"
    )

    # Initialize variables to prevent NameErrors
    total_crews_calc = 0.0
    base_crews = 0.0
    base_sorties = 0.0
    overhead_sorties = 0.0
    overhead_crews = 0.0

    # --- 1. CAF MODE ---
    if demand_mode == "CAF (Crew Ratio + Overhead)":
        c1, c2 = st.columns(2)
        with c1:
            crew_ratio = st.number_input(
                "Crew Ratio", 
                value=1.2, 
                step=0.1, 
                key="rim_crew_ratio_beta",
                help="Enter 0.0 here to ignore PAI-based crews and compute requirement based on Overhead Pools only."
            )
            base_crews = crew_ratio * rim_pai
        with c2:
            spcm = st.number_input("Base Sorties/Crew/Mo", value=4.0, step=0.5, key="rim_spcm_beta")
        
        base_sorties = base_crews * spcm
        total_crews_calc = base_crews

        with st.expander("➕ Add CAF Overhead Pools (CMR/BMC)", expanded=False):
            st.caption("Specific pools for Flight Leads (FL) and Wingmen (WG)")
            oh_c1, oh_c2 = st.columns(2)
            with oh_c1:
                cfl_n = st.number_input("CMR FL (#)", value=0, step=1)
                cwg_n = st.number_input("CMR WG (#)", value=0, step=1)
                bfl_n = st.number_input("BMC FL (#)", value=0, step=1)
                bwg_n = st.number_input("BMC WG (#)", value=0, step=1)
            with oh_c2:
                cfl_s = st.number_input("CMR FL Sorties/Mo", value=4.0, step=0.5)
                cwg_s = st.number_input("CMR WG Sorties/Mo", value=4.0, step=0.5)
                bfl_s = st.number_input("BMC FL Sorties/Mo", value=2.0, step=0.5)
                bwg_s = st.number_input("BMC WG Sorties/Mo", value=2.0, step=0.5)
            
            overhead_crews = cfl_n + cwg_n + bfl_n + bwg_n
            overhead_sorties = (cfl_n * cfl_s) + (cwg_n * cwg_s) + (bfl_n * bfl_s) + (bwg_n * bwg_s)
            total_crews_calc += overhead_crews

    # --- 2. MAF MODE ---
    elif demand_mode == "MAF (Hours + Overhead)":
        c1, c2, c3 = st.columns(3)
        with c1:
            maf_ratio = st.number_input("Crew Ratio", value=2.0, key="maf_ratio")
            base_crews = maf_ratio * rim_pai
        with c2:
            hrs_per_crew = st.number_input("Target Hours/Crew/Mo", value=20.0, key="maf_hrs_crew")
        with c3:
            maf_asd = st.number_input("Planned ASD (Hours)", value=4.5, key="maf_asd")
        
        base_sorties = (base_crews * hrs_per_crew) / max(0.1, maf_asd)
        total_crews_calc = base_crews

        with st.expander("➕ Add MAF Overhead Pools", expanded=False):
            oh_n = st.number_input("Staff/IP Crews (#)", value=0, step=1)
            oh_s = st.number_input("Staff Sorties/Crew/Mo", value=2.0, step=0.5)
            overhead_crews = oh_n
            overhead_sorties = oh_n * oh_s
            total_crews_calc += overhead_crews

    # --- 3. TRAINING MODE ---
    else:
        tr1, tr2, tr3 = st.columns(3)
        with tr1:
            ns_studs = st.number_input("Student Crews (#)", value=10, key="ns_trg_student_crews")
        with tr2:
            ns_spcm = st.number_input("Sorties/Stud/Mo", value=8.0, key="ns_trg_spcm_student")
        with tr3:
            ns_refly = st.slider("Refly %", 0, 30, 10, key="ns_trg_refly_rate") / 100.0
        
        ip_sorties = st.number_input("Monthly IP Sorties (Total)", value=30, key="ns_trg_ip_sorties_month")
        
        base_crews = ns_studs # Students are the base
        total_crews_calc = ns_studs
        base_sorties = (ns_studs * ns_spcm) / max(1e-6, (1.0 - ns_refly))
        overhead_sorties = ip_sorties # IPs treated as overhead workload here

    # --- THE FUNNEL MATH ---
    monthly_total_sorties = base_sorties + overhead_sorties
    daily_exec = monthly_total_sorties / max(1, om_days)
    daily_sched = daily_exec / max(1e-6, (1.0 - attr_rate))
    aircraft_required = math.ceil(daily_sched / max(0.1, turn_factor))

    # ==========================================
    # RIM SCORECARD (The "Why" Analysis)
    # ==========================================
    st.markdown("---")
    st.markdown("### 📋 RIM Scorecard (Structure vs. Maintenance vs. Execution)")
    
    # Calculate the three layers of "Truth"
    # 1. Structure Score: Do we OWN enough jets? (Possessed - Requirement)
    score_struct = possessed - aircraft_required
    
    # 2. Maintenance Score: Are enough jets FIXED? (EP Home - Requirement)
    score_maint = ep_home - aircraft_required
    
    # 3. Execution Score: Are enough jets AVAILABLE? (Avail - Requirement)
    # (This accounts for the Ops Holds like Spares and Alert)
    score_exec = avail_eff - aircraft_required

    s_col1, s_col2, s_col3 = st.columns(3)
    
    with s_col1:
        st.metric(
            "1. Structure Score", 
            f"{score_struct} Tails", 
            "Surplus" if score_struct >= 0 else "Shortage",
            help="Possessed Inventory vs. Requirement. If this is Red, you simply don't own enough aircraft."
        )
        
    with s_col2:
        st.metric(
            "2. Maintenance Score", 
            f"{score_maint} Tails", 
            delta_color="normal",
            help="Effective Possessed (EP) vs. Requirement. If Structure is Green but this is Red, your break rate (NMC) is the killer."
        )
        
    with s_col3:
        st.metric(
            "3. Execution Score", 
            f"{score_exec} Tails", 
            delta_color="normal",
            help="Final Availability vs. Requirement. If Maint is Green but this is Red, your Ops Holds (Spares/Alert) are too high."
        )

    # Diagnostic Message
    if score_exec >= 0:
        st.success("✅ **Healthy:** You can support the flying schedule while protecting spares and alert.")
    elif score_maint >= 0:
        st.warning("⚠️ **Ops Risk:** Maintenance can support the sorties, but you are eating into your Spares/Alert buffers.")
    elif score_struct >= 0:
        st.error(f"🚨 **Maintenance Limit:** You own enough jets, but too many are broken. You need {abs(score_maint)} more MC tails.")
    else:
        st.error(f"🛑 **Structure Limit:** You physically do not own enough aircraft to fly this schedule. Shortage: {abs(score_struct)}.")

    # ==========================================
    # OUTPUT: VERIFIABLE MATH SUMMARY
    # ==========================================
    st.markdown("### 🏹 Demand Funnel Assessment")
    f_c1, f_c2, f_c3, f_c4, f_c5 = st.columns(5)
    f_c1.metric("Total Crews", f"{total_crews_calc:.1f}")
    f_c2.metric("Mo. Sorties", f"{int(monthly_total_sorties)}")
    f_c3.metric("Daily Exec", f"{daily_exec:.1f}")
    f_c4.metric("Daily Sched", f"{daily_sched:.1f}")
    
    margin = avail_eff - aircraft_required
    
    # FIX: Always use "normal" so Positive=Green (Surplus) and Negative=Red (Shortage)
    f_c5.metric("RIM Req", f"{aircraft_required} Tails", f"{margin} Margin", delta_color="normal")

    with st.expander("📒 Math Receipts (Verifiable Breakdown)", expanded=True):
        st.write(f"**1. Crew Calculation:** {base_crews:.1f} (Base) + {overhead_crews:.1f} (Overhead) = **{total_crews_calc:.1f} Total Crews**")
        st.write(f"**2. Sortie Demand:** {base_sorties:.1f} (Base/Workload) + {overhead_sorties:.1f} (Overhead/IP) = **{monthly_total_sorties:.1f} Monthly Sorties**")
        st.write(f"**3. Daily Floor:** {monthly_total_sorties:.1f} ÷ {om_days} O&M Days = **{daily_exec:.2f} Sorties/Day**")
        st.write(f"**4. Scheduling Overhead:** {daily_exec:.2f} ÷ (1 - {attr_rate}) Attrition = **{daily_sched:.2f} Lines/Day**")
        st.write(f"**5. Iron Requirement:** {daily_sched:.2f} ÷ {turn_factor} Turn Factor = **{aircraft_required} Aircraft**")
        
    # ==========================================
    # 3. TURN PATTERN RECOMMENDATION (The "Go" Schedule)
    # ==========================================
    st.markdown("---")
    st.subheader("🧮 Step 3: Recommended Turn Pattern")

    # --- INPUTS ---
    tp_c1, tp_c2 = st.columns([2, 1])
    with tp_c1:
        commit_cap = st.slider("Max Fleet Commitment % (Risk Tolerance)", 40, 100, 70, help="Max % of fleet you are willing to launch at once.") / 100.0
    with tp_c2:
        surge_mode = st.checkbox("Enable Surge (3rd Go)", value=False, help="Spreads demand into a 3rd wave.")

    # --- LOGIC ---
    req_lines = daily_sched # From Step 2 Funnel
    tf_used = max(0.1, turn_factor)
    
    # 1. Calculate the 'Front' (AM Go)
    # If TF=1.5, we need 1.5 sorties per jet. So 15 lines / 1.5 = 10 jets.
    req_am = math.ceil(req_lines / tf_used)
    
    # 2. Calculate the 'Back' (PM / Go3)
    if surge_mode and tf_used > 1.0:
        total_sorties = math.ceil(tf_used * req_am)
        remaining = max(total_sorties - req_am, 0)
        req_pm = math.ceil(remaining * 0.60) # 60/40 split for surge
        req_go3 = remaining - req_pm
        pattern_str = f"{req_am} × {req_pm} × {req_go3}"
    else:
        # Standard 2-Go
        req_pm = math.ceil(req_am * (tf_used - 1.0)) if tf_used > 1 else 0
        req_pm = min(req_pm, req_am) # Cannot turn more than you land
        req_go3 = 0
        pattern_str = f"{req_am} × {req_pm}"

    # 3. Feasibility Check
    max_launch = math.floor(avail_eff * commit_cap)
    spares_at_launch = avail_eff - req_am
    turn_rate = (req_pm / req_am * 100.0) if req_am > 0 else 0.0

    # ==========================================
    # OUTPUT: THE PATTERN CARD
    # ==========================================
    # Center-stage the "Equation"
    st.markdown(f"<h2 style='text-align: center; color: #3498db;'>Pattern: {pattern_str}</h2>", unsafe_allow_html=True)
    
    # The Assessment Table
    p_col1, p_col2, p_col3 = st.columns(3)
    
    with p_col1:
        st.markdown("##### 1. Front Lines (AM)")
        st.metric("AM Go Size", f"{req_am} Jets")
        if req_am > max_launch:
            st.error(f"🚨 UNSUPPORTABLE: Cap is {max_launch}")
        else:
            st.success(f"✅ Feasible (Using {req_am/avail_eff:.0%} of Fleet)")

    with p_col2:
        st.markdown("##### 2. Turn Logic (PM)")
        st.metric("PM Go Size", f"{req_pm} Jets")
        st.metric("Effective Turn Rate", f"{turn_rate:.0f}%", help="Percentage of AM jets that must turn to fly PM.")

    with p_col3:
        st.markdown("##### 3. Risk (Spares)")
        st.metric("Spares on Ramp", f"{int(spares_at_launch)}", help="Available - AM Go Size")
        if spares_at_launch < 1:
            st.warning("⚠️ High Risk: No spares for AM launch.")
        elif spares_at_launch < 2:
            st.info("⚠️ Moderate Risk: 1 spare available.")
        else:
            st.success("🛡️ Protected: Healthy spare pool.")

    # Plain English Summary
    with st.expander("📝 Read-ahead (Commander's Narrative)", expanded=True):
        st.write(
            f"To meet the daily requirement of **{req_lines:.1f} scheduled lines** with a Turn Factor of **{tf_used:.2f}**: "
            f"You must launch **{req_am}** aircraft in the first Go. "
            f"Maintenance must turn **{req_pm}** of those ({turn_rate:.0f}%) for the second Go. "
            f"This leaves **{int(spares_at_launch)}** spares on the ramp for the first launch."
        )

    # ==========================================
    # 4. NORTH STAR (Annual FHP Reverse Engineer)
    # ==========================================
    st.markdown("---")
    st.subheader("🎯 Step 4: North Star (Annual Target Planner)")
    st.caption("Reverse-engineer your fleet requirement from an annual flying hour goal.")

    ns_c1, ns_c2, ns_c3 = st.columns(3)
    with ns_c1:
        ns_target = st.number_input("Annual FHP Target", value=100000.0, step=500.0)
    with ns_c2:
        ns_asd = st.number_input("Avg Sortie Duration", value=2.0, step=0.1)
    with ns_c3:
        ns_om = st.number_input("Annual Fly Days", value=260)

    if ns_target > 0:
        # The Reverse Math
        total_sorties = ns_target / max(0.1, ns_asd)
        daily_req = total_sorties / max(1, ns_om)
        daily_gross = daily_req / max(1e-6, (1.0 - attr_rate))
        ns_tails = math.ceil(daily_gross / max(0.1, turn_factor))
        
        margin_ns = avail_eff - ns_tails
        
        # Display
        n1, n2, n3, n4 = st.columns(4)
        n1.metric("Total Sorties", f"{int(total_sorties):,}")
        n2.metric("Daily Gross", f"{daily_gross:.1f}")
        n3.metric("Tails Required", f"{ns_tails}")
        n4.metric("Margin", f"{margin_ns}", delta_color="normal" if margin_ns >= 0 else "inverse")
        
        if margin_ns < 0:
            st.warning(f"⚠️ To fly {ns_target:,.0f} hours, you need {abs(margin_ns)} more tails than you have.")

# ─── SPECTRE Introduction ───────────────────────────────────
elif sim_choice == "SPECTRE Flight Manual":
    st.header("📘 SPECTRE Flight Manual")

    st.markdown("""
    ## **SPECTRE**
    **Sortie Projection Execution Capacity and Throughput for Reliability and Evaluation**

    **SPECTRE** is a decision-support tool built to help translate **fleet structure, maintenance reality, personnel capacity, and crew demand**
    into a clear understanding of **what can actually be scheduled, executed, and sustained**.

    It is designed to bridge the gap between:
    - **requirements** (what the unit must produce),
    - **capacity** (what the fleet and maintainers can support),
    - and **risk** (what is likely to break, slip, or fail under real-world conditions).
    """)

    st.subheader("🧭 How SPECTRE Thinks")

    fig_flow = go.Figure()

    def add_box(x, y, text, fill):
        fig_flow.add_annotation(
            x=x,
            y=y,
            text=text,
            showarrow=False,
            align="center",
            bordercolor="black",
            borderwidth=1.5,
            borderpad=6,
            bgcolor=fill,
            font=dict(size=13, color="black"),
            width=190,
            height=72,
        )

    # Input layer
    add_box(0.12, 0.82, "Fleet Structure<br>TAI / PAI / Depot / UPNR / NMC", "#dbeafe")
    add_box(0.12, 0.57, "Maintenance Reality<br>Break / Fix / Attrition / MMH/FHR", "#fde68a")
    add_box(0.12, 0.32, "Personnel Capacity<br>Auth / Asgn / Wrench-Turners / UTE", "#dcfce7")
    add_box(0.12, 0.07, "Crew / Demand Signal<br>SPCM / TF / OM Days / Requirements", "#f3e8ff")

    # Engine layer
    add_box(0.50, 0.82, "Annual Models", "#e5e7eb")
    add_box(0.50, 0.57, "Weekly Simulation", "#e5e7eb")
    add_box(0.50, 0.32, "Personnel Simulation", "#e5e7eb")
    add_box(0.50, 0.07, "RIM / North Star", "#e5e7eb")

    # Output layer
    add_box(0.88, 0.68, "Capacity<br>What can be supported?", "#d1fae5")
    add_box(0.88, 0.40, "Risk & Bottlenecks<br>What is limiting execution?", "#fee2e2")
    add_box(0.88, 0.12, "Requirement Reality<br>What must exist to meet demand?", "#e0e7ff")

    # Arrows
    arrow_specs = [
        (0.22, 0.82, 0.42, 0.82),
        (0.22, 0.57, 0.42, 0.57),
        (0.22, 0.32, 0.42, 0.32),
        (0.22, 0.07, 0.42, 0.07),

        (0.58, 0.82, 0.80, 0.68),
        (0.58, 0.57, 0.80, 0.40),
        (0.58, 0.32, 0.80, 0.40),
        (0.58, 0.07, 0.80, 0.12),
    ]

    for x0, y0, x1, y1 in arrow_specs:
        fig_flow.add_annotation(
            x=x1, y=y1, ax=x0, ay=y0,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True,
            arrowhead=2,
            arrowsize=1,
            arrowwidth=1.8,
            arrowcolor="black"
        )

    fig_flow.update_xaxes(visible=False, range=[0, 1])
    fig_flow.update_yaxes(visible=False, range=[-0.02, 0.94])

    fig_flow.update_layout(
        height=520,
        margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor="white",
        plot_bgcolor="white",
    )

    st.plotly_chart(fig_flow, use_container_width=True, key="spectre_flight_manual_workflow")
    
    with st.expander("1) Mission and Vision", expanded=True):
        st.markdown("""
        ### **Mission**
        To provide commanders, planners, and analysts a practical modeling environment that converts
        aircraft availability, maintenance burden, manpower capacity, and operational demand into
        defensible sortie generation insight.

        ### **Vision**
        To become a trusted readiness and planning framework that helps units move beyond static metrics
        and toward dynamic, evidence-based decision-making—linking structure, performance, maintenance,
        and manpower into one operational picture.

        ### **What SPECTRE is meant to answer**
        - What can we **realistically execute** this week or month?
        - What is limiting us: **structure, maintenance, manpower, or crews**?
        - How much risk exists in the current plan?
        - What would have to change to meet the requirement?
        """)

    with st.expander("2) What each mode does", expanded=False):
        st.markdown("""
        ### **Weekly Simulation**
        Models near-term execution reality.
        - Simulates week-by-week flying execution using break/fix, attrition, and schedule assumptions
        - Helps answer: **Can we execute this plan?**
        - Outputs availability distributions, schedule risk, and confidence bands

        ### **Historical Annual / Annual Capacity Views**
        Models fleet behavior over time.
        - Helps characterize aircraft capacity across a longer planning horizon
        - Supports expected outcomes, trends, and degradation effects across the year

        ### **Personnel Simulation**
        Models maintenance labor capacity.
        - Converts authorized/assigned manpower, monthly drains, UTE, and labor requirements
          into manpower-driven sortie support
        - Helps answer: **Do I have enough maintainers to support the flying requirement?**
        - Can optionally use **MMH/FHR** to vary labor burden by month

        ### **RIM / North Star Analysis**
        Models requirement reality.
        - Converts crew demand and FHP targets into aircraft required
        - Applies fleet structure, reservations, NMC bins, and crew demand logic
        - Helps answer: **How many aircraft do I need to meet the requirement?**
        """)

    with st.expander("3) 90-second workflow", expanded=False):
        st.markdown("""
        ### **Step A — Define the problem**
        Decide whether the question is primarily about:
        - **execution risk** (Weekly),
        - **fleet capacity over time** (Annual),
        - **manpower supportability** (Personnel),
        - or **aircraft required to meet demand** (RIM / North Star)

        ### **Step B — Build the inputs**
        Depending on the module, define:
        - fleet structure
        - degradation / break-fix assumptions
        - monthly goals
        - manpower / workcenter strength
        - crew demand / FHP requirements
        - attrition and turn assumptions

        ### **Step C — Run and interpret**
        Read:
        - what the model says is **possible**
        - what is **driving the limit**
        - how much **margin or risk** exists
        - and what variables must move to change the outcome
        """)

    with st.expander("4) Key definitions", expanded=False):
        st.markdown("""
        - **TAI**: Total Aircraft Inventory. Total tails assigned to the unit.
        - **PAI**: Primary Assigned Inventory. Tails resourced to support the crew and flying hour program.
        - **BAI**: Backup Aircraft Inventory. Tails that preserve the program when Depot/UPNR reduces possession.
        - **Depot / UPNR**: Aircraft not possessed and not available to schedule.
        - **EP**: Effective Possessed. Aircraft remaining after structural degraders and major bins.
        - **NMC Flyable**: Aircraft coded NMC but still capable of limited scheduling use; considered headroom, not true EP.
        - **Turn Factor (TF)**: Sorties per jet per fly day.
        - **Attrition**: Sorties lost due to weather, aborts, cancels, or other execution losses.
        - **MMH/FHR**: Maintenance Man-Hours per Flying Hour; used to estimate labor burden.
        - **LPS**: Labor Hours per Sortie; maintenance labor required to support one sortie.
        - **UTE**: Utilization of effective maintenance labor per day by skill level.
        - **Manning Health**: Assigned manpower relative to authorized manpower.
        - **Wrench Turners**: Effective maintainers available for production after absences and out-of-hide losses.
        """)

    with st.expander("5) MC vs AA (How SPECTRE Uses Them)", expanded=False):
        st.markdown("""
        ### **Definitions**
        - **MC Rate** = **MC Hours / Possessed Hours**  
          *What I did with the equipment I physically possessed.*  
          This reflects **maintenance performance** on aircraft that were actually present.

        - **AA Rate** = **MC Hours / TAI Hours**  
          *What I did with the equipment assigned to me.*  
          This reflects **structural availability** and is sensitive to Depot/UPNR, deployments, and off-station effects.

        ### **Annual First-Look Modeling Rule**
        SPECTRE separates **Structure** from **Performance**:

        **1) Structure removes tails at home**
        - TAI_home = TAI − Degraders − Depot/UPNR − Deployments − TDY − Scheduled Mx − Unscheduled Mx reserve

        **2) Performance applies to what remains**
        - Flyable_home ≈ TAI_home × MC_rate

        ### **Why AA is still shown**
        AA remains useful for context and validation:
        - If modeled availability is far below historical AA, structure may be over-binned
        - If MC is healthy but AA is poor, the main problem is likely **possession / structure**, not maintenance execution
        """)

    with st.expander("6) Interpreting the output", expanded=False):
        st.markdown("""
        - **Executed requirement**: What must actually occur to satisfy the mission or crew demand
        - **Scheduled requirement**: What must be scheduled to achieve the executed requirement after attrition
        - **Capacity**: What the fleet or manpower can realistically support
        - **Margin**: The distance between required and achievable output
        - **Risk**: The probability that the plan fails due to break/fix, attrition, or insufficient capacity
        - **Limiting factor**: The variable or shop most responsible for the constraint
        """)

    with st.expander("7) Personnel Simulation — how to use it", expanded=False):
        st.markdown("""
        The Personnel Simulation estimates how much sortie support your maintainers can provide.

        ### **Core Inputs**
        - **TAI** for people-per-aircraft context
        - **Labor Hrs/Sortie** as the baseline labor burden
        - **ASD** (Average Sortie Duration) when using MMH/FHR-derived labor burden
        - **Monthly drains** for Leave, TDY, Deploy, and Out-of-Hide workload
        - **Workcenters** with Authorized and Assigned manpower by skill level
        - **UTE rates** for 3-, 5-, and 7-level maintainers

        ### **Optional MMH/FHR Input**
        Users may upload an **MMH/FHR template by month**.
        When provided, SPECTRE converts that factor into a month-specific labor burden:

        **Labor Hrs/Sortie (month) = MMH/FHR × ASD**

        If no MMH/FHR is provided for a month, SPECTRE falls back to the global **Labor Hrs/Sortie** value.

        ### **Personnel Outputs**
        - Manning Health
        - Mission-Ready Rate
        - Wrench-Turner availability
        - Supported sorties by month
        - Shop bottlenecks
        - Utilization heatmap
        """)

    with st.expander("📐 Formulas (North Star / RIM)", expanded=False):
        show_example = st.toggle("Show example (numbers applied)", value=False, key="ns_formula_example")

        st.markdown("""
        ### Definitions (inputs)
        - **PAI** = Primary Aircraft Inventory (tails resourced for crews/FHP)
        - **CR** = Crew Ratio (crews per PAI)
        - **SPCM** = Sorties per Crew per Month
        - **OM** = O&M Days in Month (fly days)
        - **TF** = Turn Factor (sorties per jet per fly day)
        - **α** = Attrition rate (0–1). Example: 20% → α = 0.20
        - **Extra crews** = additional crew pools (CMR/BMC Wingmen/FL, etc.)

        **Training (NS Trg) additions**
        - **Student crews** = number of student crews in training
        - **SPCM_student** = sorties per student crew per month
        - **Refly** = fraction of student sorties that must be repeated (0–1)
        - **IP sorties** = instructor pilot sorties required per month (monthly total)

        ---

        ## 1) Crew-only North Star (base crews via crew ratio)

        **Step 1 — Base crews**
        - **Crews_base = ceil(CR × PAI)**

        **Step 2 — Monthly executed sorties requirement**
        - **S_exec_month = Crews_base × SPCM**

        **Step 3 — Daily executed requirement**
        - **S_exec_day = ceil(S_exec_month ÷ OM)**

        **Step 4 — Daily scheduled lines required**
        - **S_sched_day = ceil(S_exec_day ÷ (1 − α))**

        **Step 5 — Aircraft required**
        - **A_req = ceil(S_sched_day ÷ TF)**

        ---

        ## 2) Crew + Overhead

        **Step 1 — Extra crews monthly sorties**
        For each overhead pool *i*:
        - **S_i = ceil(Crews_i × SPCM_i)**

        Then:
        - **S_extra_month = Σ S_i**

        **Step 2 — Total executed monthly sorties**
        - **S_exec_month = (Crews_base × SPCM) + S_extra_month**

        Then:
        - **S_exec_day = ceil(S_exec_month ÷ OM)**
        - **S_sched_day = ceil(S_exec_day ÷ (1 − α))**
        - **A_req = ceil(S_sched_day ÷ TF)**

        ---

        ## 3) Overhead-only mode
        - **S_exec_month = Σ ceil(Crews_i × SPCM_i)**
        - **S_exec_day = ceil(S_exec_month ÷ OM)**
        - **S_sched_day = ceil(S_exec_day ÷ (1 − α))**
        - **A_req = ceil(S_sched_day ÷ TF)**

        ---

        ## 4) NS Trg (Training Flight)
        - **S_student_effective = Student_crews × SPCM_student**
        - **S_student_gross = S_student_effective ÷ (1 − Refly)**
        - **S_exec_month = S_student_gross + IP_sorties_month**
        - **S_exec_day = ceil(S_exec_month ÷ OM)**
        - **S_sched_day = ceil(S_exec_day ÷ (1 − α))**
        - **A_req = ceil(S_sched_day ÷ TF)**

        ---

        ## 5) Operational Requirements (non-crew) effects on availability
        - **Op_total = Spares + Trainers + FleetMgmt + Contingency + Alert**
        - **Op_reserved = min(EP_home, Op_total)**
        - **Avail_FHP = max(EP_home − Op_reserved, 0)**
        - **Avail_eff = Avail_FHP + NMC_flyable**

        ---

        ## 6) Turn Pattern implication (2-Go baseline)
        - **PM_turns ≈ floor(AM × (TF − 1))**
        - **Total sorties/day ≈ AM + PM**
        """)

        if show_example:
            st.markdown("""
            ### Example (numbers applied)

            **Operational (Crew-only)**
            - PAI=16, CR=1.2 ⇒ Crews_base=ceil(1.2×16)=ceil(19.2)=20  
            - SPCM=4 ⇒ S_exec_month=20×4=80  
            - OM=20 ⇒ S_exec_day=ceil(80/20)=4  
            - α=0.20 ⇒ S_sched_day=ceil(4/0.8)=ceil(5)=5  
            - TF=1.5 ⇒ A_req=ceil(5/1.5)=ceil(3.33)=4  

            **Training (NS Trg)**
            - Student_crews=12, SPCM_student=6 ⇒ S_student_effective=72  
            - Refly=10% ⇒ S_student_gross=72/0.9=80  
            - IP_sorties_month=20 ⇒ S_exec_month=100  
            - OM=20 ⇒ S_exec_day=ceil(100/20)=5  
            - α=0.20 ⇒ S_sched_day=ceil(5/0.8)=ceil(6.25)=7  
            - TF=1.5 ⇒ A_req=ceil(7/1.5)=ceil(4.67)=5
            """)

    # ---- Example Toggle -------------------------------------------------
    show_example = st.checkbox("Show worked example (formulas + numbers)", value=False, key="howto_show_example")

    if show_example:
        st.markdown("### Worked Example")

        pai = int(st.session_state.get("rim_pai", st.session_state.get("rim_pai_beta", 16)))
        cr = float(st.session_state.get("rim_crew_ratio_beta", 1.2))
        spcm = float(st.session_state.get("rim_spcm_beta", 4.0))
        om = int(st.session_state.get("rim_om_days_beta", 20))
        tf = float(st.session_state.get("weekly_turn_factor", st.session_state.get("rim_tf_manual_beta", 1.5)))

        attr_pct = float(st.session_state.get("rim_attr_rate_beta", 20.0))
        alpha = max(0.0, min(0.95, attr_pct / 100.0))

        def get_int(key: str, default: int = 0) -> int:
            try:
                return int(st.session_state.get(key, default))
            except Exception:
                return default

        def get_float(key: str, default: float = 0.0) -> float:
            try:
                return float(st.session_state.get(key, default))
            except Exception:
                return default

        overhead_groups = [
            ("CMR Wingmen",      get_int("rim_cmr_wg_count", 0), get_float("rim_cmr_wg_spcm", 0.0)),
            ("CMR Flight Leads", get_int("rim_cmr_fl_count", 0), get_float("rim_cmr_fl_spcm", 0.0)),
            ("BMC Wingmen",      get_int("rim_bmc_wg_count", 0), get_float("rim_bmc_wg_spcm", 0.0)),
            ("BMC Flight Leads", get_int("rim_bmc_fl_count", 0), get_float("rim_bmc_fl_spcm", 0.0)),
        ]

        crews_base = math.ceil(cr * pai)
        s_exec_month = crews_base * spcm
        s_exec_day = math.ceil(s_exec_month / max(1, om))
        s_sched_day = math.ceil(s_exec_day / max(1e-6, (1.0 - alpha)))
        a_req = math.ceil(s_sched_day / max(1e-6, tf))

        st.markdown(
            f"""
**Inputs used**
- PAI = **{pai}**
- Crew Ratio (CR) = **{cr:.2f}**
- SPCM = **{spcm:.2f}**
- OM days = **{om}**
- TF = **{tf:.2f}**
- Attrition α = **{alpha:.0%}**

---

### A) Crew-only (base crews via ratio)

**1) Base crews**
- Crews_base = ceil(CR × PAI)  
- Crews_base = ceil({cr:.2f} × {pai}) = ceil({cr*pai:.2f}) = **{crews_base}**

**2) Monthly executed sorties**
- S_exec_month = Crews_base × SPCM  
- S_exec_month = {crews_base} × {spcm:.2f} = **{s_exec_month:.0f}**

**3) Daily executed requirement**
- S_exec_day = ceil(S_exec_month ÷ OM)  
- S_exec_day = ceil({s_exec_month:.0f} ÷ {om}) = ceil({s_exec_month/om:.2f}) = **{s_exec_day}**

**4) Daily scheduled lines required (undo attrition)**
- S_sched_day = ceil(S_exec_day ÷ (1 − α))  
- S_sched_day = ceil({s_exec_day} ÷ (1 − {alpha:.2f})) = ceil({s_exec_day/(1-alpha):.2f}) = **{s_sched_day}**

**5) Aircraft required**
- A_req = ceil(S_sched_day ÷ TF)  
- A_req = ceil({s_sched_day} ÷ {tf:.2f}) = ceil({s_sched_day/tf:.2f}) = **{a_req}**
"""
        )

        s_extra_month = 0
        used_groups = []
        for name, cnt, grp_spcm in overhead_groups:
            if cnt > 0 and grp_spcm > 0:
                s_i = math.ceil(cnt * grp_spcm)
                s_extra_month += s_i
                used_groups.append((name, cnt, grp_spcm, s_i))

        if used_groups:
            s_exec_month_total = s_exec_month + s_extra_month
            s_exec_day_total = math.ceil(s_exec_month_total / max(1, om))
            s_sched_day_total = math.ceil(s_exec_day_total / max(1e-6, (1.0 - alpha)))
            a_req_total = math.ceil(s_sched_day_total / max(1e-6, tf))

            lines = []
            for (name, cnt, grp_spcm, s_i) in used_groups:
                lines.append(f"- {name}: ceil({cnt} × {grp_spcm:.2f}) = **{s_i}** sorties/month")

            st.markdown(
                f"""
---

### B) Crew + Overhead (ratio crews + extra pools)

**Overhead pools included**
{chr(10).join(lines)}

**Extra monthly executed sorties**
- S_extra_month = Σ ceil(Crews_i × SPCM_i) = **{s_extra_month}**

**Total executed monthly sorties**
- S_exec_month_total = S_exec_month + S_extra_month  
- = {s_exec_month:.0f} + {s_extra_month} = **{s_exec_month_total:.0f}**

**Daily executed**
- S_exec_day_total = ceil({s_exec_month_total:.0f} ÷ {om}) = **{s_exec_day_total}**

**Daily scheduled (after attrition)**
- S_sched_day_total = ceil({s_exec_day_total} ÷ (1 − {alpha:.2f})) = **{s_sched_day_total}**

**Aircraft required**
- A_req_total = ceil({s_sched_day_total} ÷ {tf:.2f}) = **{a_req_total}**
"""
            )
        else:
            st.info("No overhead pools are currently set (>0 crews and >0 SPCM). Add values in Crew Overhead to see Crew+Overhead and Overhead-only examples.")

        if used_groups:
            s_exec_month_oh = s_extra_month
            s_exec_day_oh = math.ceil(s_exec_month_oh / max(1, om))
            s_sched_day_oh = math.ceil(s_exec_day_oh / max(1e-6, (1.0 - alpha)))
            a_req_oh = math.ceil(s_sched_day_oh / max(1e-6, tf))

            st.markdown(
                f"""
---

### C) Overhead-only (ignore crew ratio; overhead pools only)

**Executed monthly sorties**
- S_exec_month = **{s_exec_month_oh}**

**Daily executed**
- S_exec_day = ceil({s_exec_month_oh} ÷ {om}) = **{s_exec_day_oh}**

**Daily scheduled (after attrition)**
- S_sched_day = ceil({s_exec_day_oh} ÷ (1 − {alpha:.2f})) = **{s_sched_day_oh}**

**Aircraft required**
- A_req = ceil({s_sched_day_oh} ÷ {tf:.2f}) = **{a_req_oh}**
"""
            )

    with st.expander("⚠️ Troubleshooting & Common Issues", expanded=False):

        st.markdown("""
    ### When results look wrong

    Most unusual outputs come from input assumptions rather than software errors.
    If a result seems unrealistic, check the items below.

    ---

    ### Personnel Simulation Issues

    **Problem:** Sortie capacity is extremely high for some months  
    **Likely cause:** Labor hours per sortie became very small.

    **Check:**
    - MMH/FHR values in the uploaded template
    - Average Sortie Duration (ASD)
    - Global Labor Hrs/Sortie input

    **Explanation:**
    SPECTRE calculates monthly labor burden using:

    `Labor Hrs/Sortie = MMH/FHR × ASD`

    If MMH/FHR is missing or very small, the model may estimate extremely low maintenance effort per sortie.

    **Fix:**
    - Ensure MMH/FHR values are realistic
    - Verify ASD is correct
    - Confirm fallback Labor Hrs/Sortie is reasonable

    ---

    ### MMH/FHR Upload Issues

    **Problem:** Uploaded MMH/FHR file does not change the results

    **Check:**
    - The template contains the columns:


    Month
    MMH/FHR


    - Month names are recognizable (October, November, etc.)

    **Explanation:**
    If the column headers or month names do not match expected values,
    SPECTRE may ignore the rows.

    **Fix:**
    Download a fresh template and copy your data into it.

    ---

    ### Workcenter Template Issues

    **Problem:** Personnel simulation runs but manpower numbers appear incorrect.

    **Check:**
    - Workcenter names exist
    - Authorized and Assigned values are numeric
    - No negative values are present

    **Explanation:**
    Workcenter manpower drives available maintenance labor.
    Incorrect values here will propagate through the simulation.

    ---

    ### Monthly Personnel Drain Issues

    **Problem:** Wrench-turner counts appear lower than expected.

    **Check the monthly drain matrix:**

    - Leave %
    - TDY %
    - Deploy %
    - Out-of-Hide %

    These values represent manpower removed from production tasks.

    High values will reduce available maintenance capacity.

    ---

    ### Interpreting Output Differences

    **Why do some months look very different from others?**

    Possible reasons include:

    - Monthly manpower drains
    - Different MMH/FHR values
    - Changes in O&M days
    - Different sortie goals
    - Workcenter bottlenecks

    SPECTRE highlights limiting factors to help identify which constraint
    is driving the result.

    ---

    ### Resetting the simulation

    If results appear inconsistent:

    1. Clear any uploaded templates
    2. Re-enter baseline values
    3. Re-upload templates if needed
    4. Run the simulation again

    This ensures the model is using the intended inputs.

    ---

    ### If something still seems incorrect

    Check the following:

    - Input units (hours vs percentages)
    - Template column headers
    - Month names in uploaded files
    - Extremely small or extremely large input values

    Most issues resolve once inputs are verified.
    """)

    st.info("Tip: Use Weekly to understand execution risk; use RIM/North Star to explain why structure, performance, or demand may not align.")
