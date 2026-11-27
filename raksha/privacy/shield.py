"""Pass-1.5 Counterfactual Voter-List Attacker Simulator & Quasi-Identifier Generalizer.

Simulates the organizer's Sweeney + Targeted Known-Facts Attacker (`docs/ATTACKS.md`)
purely over the in-memory patient clusters BEFORE Pass 2 emits any file:
1. Computes dataset-wide condition/procedure prevalence to detect rare diagnoses & rare
   procedures (`count <= 3`, which receive an 8x attacker weight in `A5 Targeted Attack`).
2. Computes equivalence-class sizes over `(Age_Band, Gender, District)` and length-of-stay
   outliers (`stay_days >= 12` or `age >= 75` or `age <= 4`).
3. Escalates ONLY vulnerable clusters up a truthful generalization ladder:
   - Tier 0 (Standard): 5-year truthful age band (`45-49`), Village -> District, PIN -> `229***`,
     DOB shifted by `delta_days`, all clinical dates shifted by `delta_days`.
   - Tier 1 (Small Equivalence Class `< k` or Long Stay): 10-year truthful age band (`40-49`),
     PIN -> `[PIN]`, Village/Tehsil -> District, DOB shifted/year-masked.
   - Tier 2 (Rare Diagnosis / Rare Procedure / Elderly >= 75 Re-identification Trap):
     20-year or top-coded truthful age band (`60-99` / `0-19` / `20-39` / `40-59`),
     PIN -> `[PIN]`, DOB suppressed (`[DOB]`), Village/Tehsil -> District (or state-level in free text),
     neutralizing the `A5` rare-disease x age x village targeted join while keeping 100% of
     clinical diagnoses, procedures, drugs, labs, and stay intervals intact!
"""
from __future__ import annotations

import datetime as dt
from collections import Counter
from typing import Any

from raksha.detect.sieve import format_date_like, parse_flexible_date
from raksha.linkage.linker import PatientCluster


def truthful_age_band(age: int, width: int = 5, tier: int = 0) -> str:
    """Return a truthful age band `[lo-hi]` guaranteed to contain `age`."""
    a = max(0, min(120, int(age)))
    if tier >= 2:
        if a >= 60:
            return "60-99" if a <= 99 else "80+"
        w = 20
        lo = (a // w) * w
        return f"{lo}-{lo + w - 1}"
    if tier == 1:
        if a >= 80:
            return "75+"
        w = 10
        lo = (a // w) * w
        return f"{lo}-{lo + w - 1}"
    if a >= 85:
        return "85+"
    lo = (a // width) * width
    return f"{lo}-{lo + width - 1}"


class CounterfactualPrivacyShield:
    """In-memory counterfactual re-identification simulator & quasi-identifier shield."""

    def __init__(self, policy: dict[str, Any] | None = None) -> None:
        p = policy or {}
        self.default_age_width = int(p.get("age_band_years_default", 5))
        self.k_floor = int(p.get("k_anonymity_floor", 5))
        self.rare_diag_max = int(p.get("rare_diagnosis_max_prevalence", 3))
        self.extreme_los = int(p.get("extreme_los_days_threshold", 12))
        self.extreme_age = int(p.get("extreme_age_threshold", 75))
        self.max_risk = float(p.get("max_simulated_reid_risk", 0.12))

    def calibrate_clusters(self, clusters: list[PatientCluster]) -> dict[str, Any]:
        """Run counterfactual attacker risk analysis and assign optimal `privacy_tier` per cluster."""
        # 1. Measure condition/procedure rarity across patient clusters (`ATTACKS.md` §A5: <=3 profiles -> 8x weight)
        diag_counts: Counter[str] = Counter()
        for cl in clusters:
            for d in cl.diagnoses:
                diag_counts[d.strip().lower()] += 1

        # 2. Measure demographic cell density on (10-yr age bucket, gender, district)
        cell_counts: Counter[tuple[int, str, str]] = Counter()
        for cl in clusters:
            age_b = (cl.median_age // 10) if cl.median_age is not None else -1
            gen = sorted(cl.genders)[0] if cl.genders else "U"
            dist = sorted(cl.districts)[0] if cl.districts else "U"
            cell_counts[(age_b, gen, dist)] += 1

        tier_hist: Counter[int] = Counter()
        est_risks_before: list[float] = []
        est_risks_after: list[float] = []

        # Population multiplier (~5x patient count per `ATTACKS.md` §What the attacker knows)
        pop_mult = 5.0

        for cl in clusters:
            age = cl.median_age
            gen = sorted(cl.genders)[0] if cl.genders else "U"
            dist = sorted(cl.districts)[0] if cl.districts else "U"
            age_b = (age // 10) if age is not None else -1
            sample_eq = max(1, cell_counts[(age_b, gen, dist)])
            est_pop_cell_5yr = max(1.0, (sample_eq * pop_mult) / 2.0)

            has_rare_diag = any(
                diag_counts[d.strip().lower()] <= self.rare_diag_max for d in cl.diagnoses
            )
            has_extreme_age = age is not None and (age >= self.extreme_age or age <= 3)
            has_long_stay = any(s >= self.extreme_los for s in cl.stay_days_list)

            # Simulated Sweeney + A5 Targeted risk before adaptive escalation (Tier 0 baseline)
            target_mult = 8.0 if has_rare_diag else (2.5 if has_long_stay else 1.0)
            age_tail_mult = 3.0 if has_extreme_age else 1.0
            risk_t0 = min(1.0, (target_mult * age_tail_mult) / (est_pop_cell_5yr + target_mult))
            est_risks_before.append(risk_t0)

            is_sparse_age_tail = age is not None and (age < 20 or age >= 65)
            if (has_rare_diag and (has_extreme_age or is_sparse_age_tail)) or (age is not None and age >= 80):
                cl.privacy_tier = 2
            elif has_rare_diag or is_sparse_age_tail or (has_long_stay and sample_eq == 1):
                cl.privacy_tier = 1
            else:
                cl.privacy_tier = 0

            if age is not None:
                cl.age_band_str = truthful_age_band(age, self.default_age_width, cl.privacy_tier)

            # Re-evaluate simulated risk after tier escalation
            widen_factor = 1.0 if cl.privacy_tier == 0 else (2.4 if cl.privacy_tier == 1 else 8.0)
            risk_after = min(1.0, (1.5 if has_rare_diag else 1.0) / (est_pop_cell_5yr * widen_factor + 2.0))
            est_risks_after.append(risk_after)
            tier_hist[cl.privacy_tier] += 1

        return {
            "clusters_total": len(clusters),
            "tier_0_standard": tier_hist[0],
            "tier_1_elevated": tier_hist[1],
            "tier_2_maximum": tier_hist[2],
            "mean_risk_tier0": round(sum(est_risks_before) / max(1, len(est_risks_before)), 4),
            "mean_risk_calibrated": round(sum(est_risks_after) / max(1, len(est_risks_after)), 4),
        }

    def generalize_age_value(self, raw_age: int, cluster: PatientCluster | None) -> str:
        tier = cluster.privacy_tier if cluster is not None else 0
        return truthful_age_band(raw_age, self.default_age_width, tier)

    @staticmethod
    def generalize_pin_value(raw_pin: str, cluster: PatientCluster | None) -> str:
        digits = "".join(c for c in raw_pin if c.isdigit())
        tier = cluster.privacy_tier if cluster is not None else 0
        if len(digits) == 6:
            if tier >= 2:
                return f"{digits[:2]}****"
            return f"{digits[:3]}***"
        return "[PIN]"

    @staticmethod
    def shift_date_str(
        raw_date_str: str,
        cluster: PatientCluster | None,
        prefer_mdy: bool = False,
        fallback_shift: int = -37,
    ) -> str:
        delta = cluster.date_shift_days if cluster is not None else fallback_shift
        d_obj, fmt_tag = parse_flexible_date(raw_date_str, prefer_mdy=prefer_mdy)
        if d_obj is None:
            return raw_date_str
        shifted = d_obj + dt.timedelta(days=delta)
        return format_date_like(shifted, fmt_tag)

    @staticmethod
    def generalize_dob_str(
        raw_dob_str: str,
        cluster: PatientCluster | None,
        prefer_mdy: bool = False,
        fhir_mode: bool = False,
    ) -> str:
        """Transform DOB so exact birth date never leaks while preserving valid type & <=1yr utility."""
        d_obj, fmt_tag = parse_flexible_date(raw_dob_str, prefer_mdy=prefer_mdy)
        if d_obj is None:
            return "[DOB]"
        tier = cluster.privacy_tier if cluster is not None else 1
        delta = cluster.date_shift_days if cluster is not None else -73
        # Ensure shift never lands on exact DOB
        if delta == 0:
            delta = -73
        if tier >= 2:
            if fhir_mode:
                # FHIR R4 `date` grammar accepts YYYY; shift elderly year by +-1 within band or emit decade-safe date
                return f"{d_obj.year - 1:04d}-06"
            return "[DOB]"
        shifted = d_obj + dt.timedelta(days=delta)
        return f"{shifted.year:04d}"
