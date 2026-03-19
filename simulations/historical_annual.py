# -*- coding: utf-8 -*-
"""
Created on Tue Jun 24 08:59:18 2025

@author: Gilmer Jenkins
"""
# simulations/historical_annual.py

import numpy as np
import pandas as pd
import math
import calendar
from simulations.simulation_base import SimulationBase
from simulations.break_fix_engine import run_month as bf2_run_month
from simulations import break_fix_engine as bf2


class HistoricalAnnualSimulation(SimulationBase):
    """
    Perform annual simulations using historical data.

    This class handles the validation and execution of simulations
    based on historical TAI and commitment rates.
    """

    def validate_params(self):
        """
        Validate that all required simulation parameters are present.

        Raises
        ------
        ValueError
            If any required keys are missing from the parameters dictionary.
        """
        required = [
            "TAI", "rates_df", "om_days", "planned_degraders",
            "turn_patterns", "commit_rates", "uncertainty"
        ]
        missing = [k for k in required if k not in self.params]
        if missing:
            raise ValueError("Missing parameter(s): " + ", ".join(missing))

    def simulate(self, trials=500):
        self.validate_params()
        
        ENABLE_BF2 = bool(self.safe_access(self.params, "enable_bf2", default=False))

        rng = np.random.default_rng()

        # --- Local Variable Extraction ---
        rates = self.params["rates_df"]
        TAI = self.safe_access(self.params, "TAI", min_val=1.0)

        # Use PAI/PAA as the pool BF2 runs against
        PAA = self.safe_access(self.params, "PAA", default=None)
        if PAA is None:
            PAA = self.safe_access(self.params, "PAI", default=None)
        
        # Last-resort fallback (keeps sim running, but prefer PAA/PAI in UI)
        if PAA is None:
            PAA = TAI

        om_days = self.params["om_days"]
        degraders = self.params["planned_degraders"]
        turn_patterns = self.params["turn_patterns"]
        commit_rates = self.params["commit_rates"]
        
        uncertainty = self.safe_access(self.params, "uncertainty", default=0.05)
        commit_thresh = self.safe_access(self.params, "commit_thresh", default=0.8) * 100
        
        # Preserve original months sequence
        months = list(range(10, 13)) + list(range(1, 10))

        planned_degraders = self.params.get("planned_degraders", {})
        planned_depot_upnr = self.params.get("planned_depot_upnr", {})
        planned_deploy_tails = self.params.get("planned_deploy_tails", {})
        planned_tdy_tails = self.params.get("planned_tdy_tails", {})
        base_seed = int(self.safe_access(self.params, "seed", default=84))


        trial_results = []

        self.bf2_daily_trace = {}
        self.bf2_daily_trace_trial = 0

        # Suppress numpy division warnings globally for the duration of the loop
        with np.errstate(divide='ignore', invalid='ignore'):
            for t in range(trials):
                
                # Deterministic per-trial RNG (so Monte Carlo varies, but is reproducible)
                rng = np.random.default_rng(base_seed + t)

                monthly = []

                for m in months: # MONTH LOOP START
                
                    # --- 1. Robust Month Matching ---
                    m_int = int(m)
                    # Convert to string to ensure we match even if types vary in the dataframe
                    month_rows = rates[rates["month_num"].astype(str).str.contains(str(m_int))]

                    if month_rows.empty:
                        # FALLBACK: Use fleet averages if month is missing
                        if not rates.empty:
                            r = rates.mean(numeric_only=True)
                        else:
                            monthly.append(self._create_empty_month(m))
                            continue
                    else:
                        r = month_rows.sample(1).iloc[0]

                    # --- 2. Historical Inputs (The "Safe" Extraction) ---
                    mc_hist = self.safe_access(r, "mc_rate", default=0.75)

                    # Keep Execution Rate! 
                    exe_base = self.safe_access(r, "execution_rate", default=0.95)
                    exe_rate = np.clip(np.random.normal(float(exe_base), float(uncertainty)), 0, 1)

                    # Scale Break Rate (Handle 25.0 vs 0.25)
                    br_raw = self.safe_access(r, "break_rate", default=0.05)
                    break_rate = br_raw / 100.0 if br_raw > 1.0 else br_raw

                    # --- 3. Fix Rates & Exp Fix Days (Scaled) ---
                    f8 = self.safe_access(r, "fix_rate_8hr", default=0.20)
                    f8 = f8 / 100.0 if f8 > 1.0 else f8

                    f12 = self.safe_access(r, "fix_rate_12hr", default=0.30)
                    f12 = f12 / 100.0 if f12 > 1.0 else f12

                    f24 = self.safe_access(r, "fix_rate_24hr", default=0.20)
                    f24 = f24 / 100.0 if f24 > 1.0 else f24

                    fix_sum = f8 + f12 + f24
                    # Calculate average days an aircraft stays in maintenance
                    exp_fix_days = (1*f8 + 2*f12 + 3*f24) / fix_sum if fix_sum > 1e-9 else 2.0

                    # --- 3. Structural Availability (Corrected for self.params) ---
                    # Pull values from the dictionaries passed in self.params
                    # We use the key names defined in your web_app.py sim_params

                    depot   = self.safe_access(self.params.get("planned_depot_upnr", {}), m)
                    deploy  = self.safe_access(self.params.get("planned_deploy_tails", {}), m)
                    tdy     = self.safe_access(self.params.get("planned_tdy_tails", {}), m)

                    # This captures your "Scheduled MX Tails" from the UI
                    nmc_sched = self.safe_access(self.params.get("planned_degraders", {}), m)

                    # Monthly O&M Days
                    days = self.safe_access(self.params.get("om_days", {}), m, min_val=1.0)

                    # Calculate possessed aircraft remaining at home station
                    possessed_home = max(0.0, float(TAI) - depot - deploy - tdy)
                    # BF2 runs against the home-station possessed pool (your PAI/PAA intent for annual)
                    paa_home = int(round(possessed_home))

                    # --- REWRITTEN SECTION 4 & 5: FLOW-BASED MC LOGIC ---

                    # 4. Turn Pattern & Maintenance Flow
                    pattern_str = str(turn_patterns.get(m, "0"))
                    pattern = [int(x) for x in pattern_str.split("x") if x.isdigit()] or [0]
                    sorties_planned_day = sum(pattern)

                    # Instead of calculating NMC for the whole month, calculate the "Daily Hangar Load"
                    # nmc_unsch represents the average number of tails down for unscheduled mx on any given day.
                    # (Daily Sorties * Break Rate) = Tails entering hangar per day
                    # (Tails entering * Exp Fix Days) = Average tails staying in hangar
                    nmc_unsch = sorties_planned_day * break_rate * exp_fix_days

                    # Total NMC cannot exceed the tails we actually have at home
                    nmc_total = min(possessed_home, nmc_sched + nmc_unsch)

                    # 5. Simulated MC & Flyable (The "First Go" Capacity)
                    if possessed_home > 0:
                        # mc_sim is the percentage of possessed aircraft NOT in the hangar
                        mc_sim = (possessed_home - nmc_total) / possessed_home
                    else:
                        mc_sim = 0.0

                    mc_sim = float(np.clip(mc_sim, 0, 1))

                    # flyable_ac represents the tails ready for the Morning Go
                    flyable_ac = int(math.floor(possessed_home * mc_sim))

                    # 6. Sortie Capacity & Turn-Forward (RECOVERY CHECK)
                    first_go_planned = pattern[0]
                    commit_cap = np.clip(self.safe_access(commit_rates, m, default=0.65), 0, 1)

                    # We can only launch what we have flyable, capped by our commitment rate
                    first_go = min(first_go_planned, int(math.floor(flyable_ac * commit_cap)))

                    # IMPORTANT: If first_go is 0 because of a high break rate, 
                    # the sim should still show the 'Potential' if maintenance were to catch up.
                    # We ensure the scheduled math doesn't drop to zero unless flyable_ac is truly 0.
                    tf = (sorties_planned_day / first_go_planned) if first_go_planned > 0 else 0.0
                    scheduled = int(min(sorties_planned_day * days, math.floor(first_go * tf * days)))
                    flown = int(math.floor(scheduled * exe_rate))

                    # --- Section 7: Maintenance Recovery & Health Checks ---

                    # Calculate how many landed broken and where they went
                    total_breaks_month = flown * break_rate
                    f8_count = total_breaks_month * f8
                    f12_count = total_breaks_month * f12
                    f24_count = total_breaks_month * f24
                    # Anything not fixed in 24 hours is a 'Long Fix'
                    long_fixes = max(0, total_breaks_month - (f8_count + f12_count + f24_count))

                    # Logic for Alerts
                    warnings = []
                    hangar_load_pct = (nmc_total / possessed_home) if possessed_home > 0 else 0.0
                    
                    if hangar_load_pct > 0.85:
                        warnings.append("CRITICAL: Fleet Saturated (Hangar > 85%)")
                    elif hangar_load_pct > 0.60:
                        warnings.append("CAUTION: High Maintenance Backlog")
                    
                    if flyable_ac < (pattern[0] if pattern else 1):
                        warnings.append("INSUFFICIENT ASSETS: Cannot meet Morning Go")

                    # --- Section 8: Final Package (In simulate) ---
                    # Suppose bf2 is optional:
                    # bf2_out is a dict you build earlier when you run the v2 engine, or None if disabled
                    
                    # --- Break/Fix v2 side-by-side (optional) ---
                    bf2_out = {}  # ALWAYS defined, even when ENABLE_BF2 is False
                    
                    if ENABLE_BF2:
                        m_int = int(m)
                    
                        # scheduled overhead tails for BF2 availability math
                        sched_oh_tails = int(round(depot + deploy + tdy + nmc_sched))
                    
                        # calendar days in month (BF2 uses fly calendar internally)
                        year_for_month = 2025 if m_int in (10, 11, 12) else 2026
                        cal_days = calendar.monthrange(year_for_month, m_int)[1]
                    
                        # BF2 expects FY-style month key like "Oct"
                        month_key_bf2 = calendar.month_abbr[m_int]  # 10 -> "Oct"
                    
                        # attempted sorties for BF2: use annual UI goal first, then rates fallback
                        attempted_sorties_month = int(round(self.safe_access(self.params.get("sortie_goal", {}), m, default=0)))
                        if attempted_sorties_month <= 0:
                            attempted_sorties_month = int(round(self.safe_access(r, "sorties_scheduled", default=0)))
                    
                        # attrition is (1 - execution)
                        attrition_rate = float(1.0 - exe_rate)
                    
                        # normalize fix probabilities for BF2 gates (must sum to 1 when breaks occur)
                        fix_total = float(f8 + f12 + f24)
                        if fix_total > 1e-9:
                            fix_p1 = float(f8 / fix_total)
                            fix_p2 = float(f12 / fix_total)
                            fix_p3 = float(f24 / fix_total)
                        else:
                            fix_p1, fix_p2, fix_p3 = 1.0, 0.0, 0.0
                    
                        # commit_rate source: you already have commit_rates by month in this sim
                        commit_rate_bf2 = float(np.clip(self.safe_access(commit_rates, m, default=0.65), 0, 1))

                        # month-specific holiday / no-fly date hooks
                        holidays_by_month = self.params.get("federal_holidays_by_month", {})
                        unit_no_fly_by_month = self.params.get("unit_no_fly_dates_by_month", {})

                        month_holidays = holidays_by_month.get(m_int, holidays_by_month.get(month_key_bf2, set()))
                        month_no_fly = unit_no_fly_by_month.get(m_int, unit_no_fly_by_month.get(month_key_bf2, set()))

                        month_holidays = set(month_holidays) if month_holidays else set()
                        month_no_fly = set(month_no_fly) if month_no_fly else set()

                        # Capture daily trace for Trial 1 only (t == 0)
                        capture_daily_trace = (t == 0)

                        if capture_daily_trace:
                            ledger, _, _, daily_rows = bf2.run_month(
                                rng=rng,
                                month_key=month_key_bf2,
                                days=int(cal_days),
                                paa=int(round(paa_home)),                 # BF2 runs vs home possessed pool
                                commit_rate=commit_rate_bf2,
                                scheduled_overhead_tails=sched_oh_tails,
                                om_days=int(round(days)),                 # requested OM days from annual sim
                                attempted_sorties_month=attempted_sorties_month,
                                attrition_rate=attrition_rate,
                                break_rate_per_executed=float(break_rate),
                                ga_rate_per_attempt=0.0,                  # TODO wire later
                                p_ga_spared=1.0,                          # TODO wire later
                                fix_p1=fix_p1, fix_p2=fix_p2, fix_p3=fix_p3,
                                r1=0, r2=0, r3=0, rL=0,
                                holidays=month_holidays,
                                family_days=month_no_fly,
                                add_one_weekend=True,
                                collect_daily=True,
                                print_days=False,
                            )
                            self.bf2_daily_trace[m_int] = pd.DataFrame(daily_rows)
                        else:
                            ledger, _, _ = bf2.run_month(
                                rng=rng,
                                month_key=month_key_bf2,
                                days=int(cal_days),
                                paa=int(round(paa_home)),                 # BF2 runs vs home possessed pool
                                commit_rate=commit_rate_bf2,
                                scheduled_overhead_tails=sched_oh_tails,
                                om_days=int(round(days)),                 # requested OM days from annual sim
                                attempted_sorties_month=attempted_sorties_month,
                                attrition_rate=attrition_rate,
                                break_rate_per_executed=float(break_rate),
                                ga_rate_per_attempt=0.0,                  # TODO wire later
                                p_ga_spared=1.0,                          # TODO wire later
                                fix_p1=fix_p1, fix_p2=fix_p2, fix_p3=fix_p3,
                                r1=0, r2=0, r3=0, rL=0,
                                holidays=month_holidays,
                                family_days=month_no_fly,
                                add_one_weekend=True,
                                print_days=False,
                            )
                    
                        # Store BF2 outputs (monthly)
                        bf2_out = {
                            "bf2_gate_1d": float(ledger.get("gate_1d", 0.0)),
                            "bf2_gate_2d": float(ledger.get("gate_2d", 0.0)),
                            "bf2_gate_3d": float(ledger.get("gate_3d", 0.0)),
                            "bf2_gate_long": float(ledger.get("gate_long", 0.0)),
                            "bf2_peak_unsched_down": float(ledger.get("peak_unsched_down", 0.0)),
                            "bf2_shortfall_days": float(ledger.get("shortfall_days", 0.0)),
                            "bf2_attempted_sorties": float(ledger.get("attempted_sorties", 0.0)),
                            "bf2_executed_sorties": float(ledger.get("executed_sorties", 0.0)),
                            "bf2_breaks_in": float(ledger.get("breaks_in", 0.0)),
                            "bf2_spares_reserved": float(ledger.get("spares_reserved", 0.0)),
                            "bf2_spare_shortfall_events": float(ledger.get("spare_shortfall_events", 0.0)),
                            "bf2_ga_not_spared": float(ledger.get("ga_not_spared", 0.0)),
                            "bf2_hangar_load_pct": (float(ledger.get("peak_unsched_down", 0.0)) / max(1.0, float(paa_home))) * 100.0,

                            # O&M / fly-day indicators
                            "bf2_calendar_fly_days": float(ledger.get("calendar_fly_days", 0.0)),
                            "bf2_requested_om_days": float(ledger.get("requested_om_days", 0.0)),
                            "bf2_effective_om_days": float(ledger.get("effective_om_days", 0.0)),
                            "bf2_fly_days_scheduled": float(ledger.get("fly_days_scheduled", 0.0)),
                            "bf2_fly_days_utilized": float(ledger.get("fly_days_utilized", 0.0)),
                            "bf2_fly_days_fully_supported": float(ledger.get("fly_days_fully_supported", 0.0)),
                        }

                    monthly.append({
                        # --- existing keys ---
                        "month": m,
                        "days": float(days),
                        "nmc_sched": float(nmc_sched),
                        "nmc_unsch": float(nmc_unsch),
                        "scheduled": scheduled,
                        "flown": flown,
                        "mc_hist": mc_hist,
                        "mc_sim": mc_sim,
                        "flyable_ac": flyable_ac,
                        "depot": depot,
                        "deploy": deploy,
                        "tdy": tdy,
                    
                        # --- BF1 / current (already in your file) ---
                        "hangar_load_pct": round(hangar_load_pct * 100, 1),
                        "fixes_8hr": round(f8_count, 1),
                        "fixes_12hr": round(f12_count, 1),
                        "fixes_24hr": round(f24_count, 1),
                        "long_fixes": round(long_fixes, 1),
                        
                        # --- BF2 / side-by-side outputs ---
                        "bf2_gate_1d": bf2_out.get("bf2_gate_1d", 0.0),
                        "bf2_gate_2d": bf2_out.get("bf2_gate_2d", 0.0),
                        "bf2_gate_3d": bf2_out.get("bf2_gate_3d", 0.0),
                        "bf2_gate_long": bf2_out.get("bf2_gate_long", 0.0),
                        "bf2_peak_unsched_down": bf2_out.get("bf2_peak_unsched_down", 0.0),
                        "bf2_shortfall_days": bf2_out.get("bf2_shortfall_days", 0.0),
                        "bf2_attempted_sorties": bf2_out.get("bf2_attempted_sorties", 0.0),
                        "bf2_executed_sorties": bf2_out.get("bf2_executed_sorties", 0.0),
                        "bf2_breaks_in": bf2_out.get("bf2_breaks_in", 0.0),
                        "bf2_spares_reserved": bf2_out.get("bf2_spares_reserved", 0.0),
                        "bf2_spare_shortfall_events": bf2_out.get("bf2_spare_shortfall_events", 0.0),
                        "bf2_ga_not_spared": bf2_out.get("bf2_ga_not_spared", 0.0),

                        # --- NEW: O&M / fly-day indicators ---
                        "bf2_calendar_fly_days": bf2_out.get("bf2_calendar_fly_days", 0.0),
                        "bf2_requested_om_days": bf2_out.get("bf2_requested_om_days", 0.0),
                        "bf2_effective_om_days": bf2_out.get("bf2_effective_om_days", 0.0),
                        "bf2_fly_days_scheduled": bf2_out.get("bf2_fly_days_scheduled", 0.0),
                        "bf2_fly_days_utilized": bf2_out.get("bf2_fly_days_utilized", 0.0),
                        "bf2_fly_days_fully_supported": bf2_out.get("bf2_fly_days_fully_supported", 0.0),
                    })

                trial_results.append(monthly)

        return trial_results, [self._summarize(trial_results, months, commit_thresh)]

    def _create_empty_month(self, m):
        return {
            "month": m, "scheduled": 0, "flown": 0, "mc_rate_hist": 0.0, "mc_rate_sim": 0.0,
            "possessed_home": 0, "nmc_sched": 0, "nmc_unsch": 0.0, "flyable_ac": 0, "first_go": 0
        }

    def _summarize(self, trial_results, months, commit_thresh):
        summary = []
        if not trial_results:
            return summary

        for idx, m in enumerate(months):
            # Helper to safely grab numeric lists across all trials
            def get_vector(key, default=np.nan):
                return np.array([t[idx].get(key, default) for t in trial_results if idx < len(t)], dtype=float)

            # 1. CORE PERFORMANCE VECTORS
            sched    = get_vector("scheduled", 0)
            flown    = get_vector("flown", 0)
            flyable  = get_vector("flyable_ac", 0)
            days_vec = get_vector("days", 20)
            
            # 2. PLANNING INPUT VECTORS
            depot_vec  = get_vector("depot", 0)
            deploy_vec = get_vector("deploy", 0)
            tdy_vec    = get_vector("tdy", 0)

            # 3. MAINTENANCE & STATS VECTORS
            mc_sim_vec  = get_vector("mc_sim")
            mc_hist_vec = get_vector("mc_hist")
            asd_vec     = get_vector("asd")
            nmc_s       = get_vector("nmc_sched", 0)
            nmc_u       = get_vector("nmc_unsch", 0)

            # 4. FIX CYCLE VECTORS
            f8_vec   = get_vector("fixes_8hr", 0)
            f12_vec  = get_vector("fixes_12hr", 0)
            f24_vec  = get_vector("fixes_24hr", 0)
            long_vec = get_vector("long_fixes", 0)
            load_vec = get_vector("hangar_load_pct", 0)

            # 5. BF2 VECTORS
            bf2_g1_vec   = get_vector("bf2_gate_1d", 0)
            bf2_g2_vec   = get_vector("bf2_gate_2d", 0)
            bf2_g3_vec   = get_vector("bf2_gate_3d", 0)
            bf2_gl_vec   = get_vector("bf2_gate_long", 0)
            bf2_peak_vec = get_vector("bf2_peak_unsched_down", 0)
            bf2_sf_vec   = get_vector("bf2_shortfall_days", 0)
            bf2_sp_vec   = get_vector("bf2_spares_reserved", 0)

            # NEW: BF2 O&M / fly-day vectors
            bf2_cal_days_vec      = get_vector("bf2_calendar_fly_days", 0)
            bf2_req_om_vec        = get_vector("bf2_requested_om_days", 0)
            bf2_eff_om_vec        = get_vector("bf2_effective_om_days", 0)
            bf2_sched_days_vec    = get_vector("bf2_fly_days_scheduled", 0)
            bf2_util_days_vec     = get_vector("bf2_fly_days_utilized", 0)
            bf2_support_days_vec  = get_vector("bf2_fly_days_fully_supported", 0)

            # 6. COMMIT MATH (Daily Demand vs Daily Supply)
            daily_req_sorties = np.divide(sched, days_vec, out=np.zeros_like(sched), where=days_vec > 0)
            commit_pct = np.divide(
                daily_req_sorties * 100.0,
                flyable,
                out=np.zeros_like(flyable),
                where=flyable > 0
            )

            valid_commit = commit_pct[np.isfinite(commit_pct)]
            over_risk = float(np.mean(valid_commit > commit_thresh) * 100.0) if len(valid_commit) > 0 else 0.0

            # 7. BUILD SUMMARY
            summary.append({
                "month": m,
                "month_name": calendar.month_abbr[m] if isinstance(m, int) else str(m),

                "scheduled_mean": float(np.nanmean(sched)),
                "flown_mean": float(np.nanmean(flown)),
                "mc_sim": float(np.nanmean(mc_sim_vec)) if not np.all(np.isnan(mc_sim_vec)) else 0.0,
                "mc_hist": float(np.nanmean(mc_hist_vec)) if not np.all(np.isnan(mc_hist_vec)) else 0.0,
                "avg_flyable": float(np.nanmean(flyable)),
                "commit_pct_mean": float(np.mean(valid_commit)) if len(valid_commit) > 0 else 0.0,
                "overcommit_risk": over_risk,
                "asd_mean": float(np.nanmean(asd_vec)) if not np.all(np.isnan(asd_vec)) else 2.0,
                "nmc_sched_mean": float(np.nanmean(nmc_s)),
                "nmc_unsch_mean": float(np.nanmean(nmc_u)),

                # Map to keys the Sand Chart expects
                "depot_mean": float(np.nanmean(depot_vec)),
                "deployment_mean": float(np.nanmean(deploy_vec)),
                "tdy_mean": float(np.nanmean(tdy_vec)),

                # BF1 / current engine means
                "fixes_8hr_mean": float(np.nanmean(f8_vec)),
                "fixes_12hr_mean": float(np.nanmean(f12_vec)),
                "fixes_24hr_mean": float(np.nanmean(f24_vec)),
                "long_fixes_mean": float(np.nanmean(long_vec)),
                "hangar_load_pct_mean": float(np.nanmean(load_vec)),

                # BF2 means
                "bf2_gate_1d_mean": float(np.nanmean(bf2_g1_vec)),
                "bf2_gate_2d_mean": float(np.nanmean(bf2_g2_vec)),
                "bf2_gate_3d_mean": float(np.nanmean(bf2_g3_vec)),
                "bf2_gate_long_mean": float(np.nanmean(bf2_gl_vec)),
                "bf2_peak_unsched_down_mean": float(np.nanmean(bf2_peak_vec)),
                "bf2_shortfall_days_mean": float(np.nanmean(bf2_sf_vec)),
                "bf2_spares_reserved_mean": float(np.nanmean(bf2_sp_vec)),

                # NEW: BF2 O&M / fly-day means
                "bf2_calendar_fly_days_mean": float(np.nanmean(bf2_cal_days_vec)),
                "bf2_requested_om_days_mean": float(np.nanmean(bf2_req_om_vec)),
                "bf2_effective_om_days_mean": float(np.nanmean(bf2_eff_om_vec)),
                "bf2_fly_days_scheduled_mean": float(np.nanmean(bf2_sched_days_vec)),
                "bf2_fly_days_utilized_mean": float(np.nanmean(bf2_util_days_vec)),
                "bf2_fly_days_fully_supported_mean": float(np.nanmean(bf2_support_days_vec)),
            })

        return summary

    def run(self):
            """
            Run the simulation trials.
    
            Parameters
            ----------
            None
    
            Returns
            -------
            results : dict
                The output of the simulation.
            """
            trials = int(self.params.get("trials", 500))
            return self.simulate(trials=trials)
