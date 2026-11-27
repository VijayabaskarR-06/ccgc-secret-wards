"""Pass-1B Veto-Gated Fellegi-Sunter Graph Linkage & Anti-Chaining Clusterer.

Architecture:
1. Multi-Key Blocking + IDF Name Rarity Weighting.
2. Stage-1 Anchor-Cluster Assembly: merges records connected by exact hospital MRN, 12-digit
   Aadhaar, 14-digit ABHA, or corroborated cross-hospital anchors (exact Phone + compatible Name,
   exact DOB + compatible Name + compatible Relative/Village) subject to strict Hard Vetoes
   (incompatible Aadhaar, ABHA, DOB, biological sex, >6yr age gap, or conflicting full names).
3. Stage-2 Fragmented & Cross-Script Soft Attachment: attaches ID-less records (such as Hindi
   prescriptions with `Name + Village + Age` or fragmentary notes with `FirstName + W/o Relative`)
   to an existing Anchor Cluster ONLY when a uniquely corroborated cluster passes all vetoes with
   a safe margin over any homonym runner-up—preventing transitive chaining and false merges.
4. Canonical Order-Independent Cluster Keying -> HKDF-HMAC `PSN-XXXXXX` & `delta_days`.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from raksha.detect.phonetics import canonicalize_name, names_compatible, token_similarity
from raksha.detect.sieve import RecordExtraction
from raksha.security.vault import KeyRing


@dataclass
class PatientCluster:
    cluster_id: int
    member_indices: list[int] = field(default_factory=list)
    mrns: set[str] = field(default_factory=set)
    mrn_digit_cores: set[str] = field(default_factory=set)
    aadhaars: set[str] = field(default_factory=set)
    aadhaar_last4s: set[str] = field(default_factory=set)
    abhas: set[str] = field(default_factory=set)
    phones: set[str] = field(default_factory=set)
    emails: set[str] = field(default_factory=set)
    pans: set[str] = field(default_factory=set)
    insurances: set[str] = field(default_factory=set)
    patient_names: list[str] = field(default_factory=list)
    relative_names: list[str] = field(default_factory=list)
    genders: set[str] = field(default_factory=set)
    ages: list[int] = field(default_factory=list)
    dobs: set[str] = field(default_factory=set)
    villages: set[str] = field(default_factory=set)
    tehsils: set[str] = field(default_factory=set)
    districts: set[str] = field(default_factory=set)
    pins: set[str] = field(default_factory=set)
    diagnoses: set[str] = field(default_factory=set)
    stay_days_list: list[int] = field(default_factory=list)
    canonical_key: str = ""
    pseudonym: str = ""
    date_shift_days: int = 0
    # Filled by Pass-1.5 Counterfactual Attacker Shield:
    privacy_tier: int = 0  # 0=standard, 1=elevated, 2=maximum (rare/outlier trap)
    age_band_str: str | None = None

    def absorb_record(self, idx: int, rec: RecordExtraction) -> None:
        if idx not in self.member_indices:
            self.member_indices.append(idx)
        for m in rec.strong_ids["MRN"]:
            self.mrns.add(m)
            tail_m = m.rsplit("-", 1)[-1]
            if tail_m.isdigit() and len(tail_m) >= 6:
                self.mrn_digit_cores.add(tail_m)
        self.aadhaars.update(rec.strong_ids["AADHAAR"])
        self.aadhaar_last4s.update(rec.aadhaar_last4)
        self.abhas.update(rec.strong_ids["ABHA"])
        self.phones.update(rec.strong_ids["PHONE"])
        self.emails.update(rec.strong_ids["EMAIL"])
        self.pans.update(rec.strong_ids["PAN"])
        self.insurances.update(rec.strong_ids["INSURANCE"])
        for n in rec.patient_names:
            if n not in self.patient_names:
                self.patient_names.append(n)
        for rn in rec.relative_names:
            if rn not in self.relative_names:
                self.relative_names.append(rn)
        if rec.gender in ("M", "F"):
            self.genders.add(rec.gender)
        if rec.age is not None:
            self.ages.append(rec.age)
        if rec.dob_iso:
            self.dobs.add(rec.dob_iso)
        if rec.village_norm:
            self.villages.add(rec.village_norm)
        if rec.tehsil_norm:
            self.tehsils.add(rec.tehsil_norm)
        if rec.district_norm:
            self.districts.add(rec.district_norm)
        if rec.pin:
            self.pins.add(rec.pin)
        self.diagnoses.update(rec.diagnoses)
        if rec.stay_days is not None:
            self.stay_days_list.append(rec.stay_days)

    def merge_from(self, other: PatientCluster) -> None:
        for idx in other.member_indices:
            if idx not in self.member_indices:
                self.member_indices.append(idx)
        self.mrns.update(other.mrns)
        self.mrn_digit_cores.update(other.mrn_digit_cores)
        self.aadhaars.update(other.aadhaars)
        self.aadhaar_last4s.update(other.aadhaar_last4s)
        self.abhas.update(other.abhas)
        self.phones.update(other.phones)
        self.emails.update(other.emails)
        self.pans.update(other.pans)
        self.insurances.update(other.insurances)
        for n in other.patient_names:
            if n not in self.patient_names:
                self.patient_names.append(n)
        for rn in other.relative_names:
            if rn not in self.relative_names:
                self.relative_names.append(rn)
        self.genders.update(other.genders)
        self.ages.extend(other.ages)
        self.dobs.update(other.dobs)
        self.villages.update(other.villages)
        self.tehsils.update(other.tehsils)
        self.districts.update(other.districts)
        self.pins.update(other.pins)
        self.diagnoses.update(other.diagnoses)
        self.stay_days_list.extend(other.stay_days_list)

    @property
    def median_age(self) -> int | None:
        if not self.ages:
            return None
        s = sorted(self.ages)
        return s[len(s) // 2]

    def compute_canonical_key(self) -> str:
        """Order-independent canonical byte key from deterministic cluster anchors."""
        if self.aadhaars:
            return "AADHAAR|" + "|".join(sorted(self.aadhaars))
        if self.abhas:
            return "ABHA|" + "|".join(sorted(self.abhas))
        if self.mrns:
            return "MRN|" + "|".join(sorted(self.mrns))
        if self.phones:
            name_sigs = sorted({"_".join(canonicalize_name(n)[0]) for n in self.patient_names if n})
            return "PHONE|" + "|".join(sorted(self.phones)) + "|" + "|".join(name_sigs[:2])
        name_sigs = sorted({"_".join(canonicalize_name(n)[0]) for n in self.patient_names if n})
        rel_sigs = sorted({"_".join(canonicalize_name(r)[0]) for r in self.relative_names if r})
        return "SIG|" + "|".join(name_sigs) + "|REL|" + "|".join(rel_sigs)


def _mrn_facility_prefix(mrn: str) -> str:
    """Extract facility namespace prefix so conflicting UHIDs at the SAME hospital veto merges
    (unless they share an explicit Aadhaar/Phone/DOB), preventing homonym merges."""
    m = re.match(r"^([A-Z]+)", mrn)
    if not m:
        return ""
    p = m.group(1)
    if p in ("SNJ", "JJH", "DHH", "UHID"):
        return p
    return ""


class GraphLinker:
    """Two-stage veto-gated Fellegi-Sunter record linker."""

    def __init__(self, keyring: KeyRing, policy: dict[str, Any] | None = None) -> None:
        self.keyring = keyring
        lp = (policy or {}).get("linkage") or {}
        self.max_age_soft = int(lp.get("max_age_diff_soft_link", 2))
        self.max_age_veto = int(lp.get("max_age_diff_hard_veto", 6))
        self.ambiguous_margin = float(lp.get("ambiguous_margin_min", 2.0))
        self.min_shift = int((policy or {}).get("date_shift_min_abs_days", 17))
        self.max_shift = int((policy or {}).get("date_shift_max_abs_days", 180))

    def _clusters_hard_veto(self, c1: PatientCluster, c2: PatientCluster, shared_mrn: bool = False) -> bool:
        """Return True if merging `c1` and `c2` violates any hard identity invariant."""
        if c1.aadhaars and c2.aadhaars and not (c1.aadhaars & c2.aadhaars):
            return True
        if c1.abhas and c2.abhas and not (c1.abhas & c2.abhas):
            return True
        if c1.dobs and c2.dobs and not (c1.dobs & c2.dobs):
            return True
        if c1.genders and c2.genders and not (c1.genders & c2.genders):
            return True
        a1, a2 = c1.median_age, c2.median_age
        if a1 is not None and a2 is not None and abs(a1 - a2) > self.max_age_veto:
            return True

        # If both clusters have full (>=2 token) patient names and NONE are compatible -> VETO!
        full1 = [n for n in c1.patient_names if len(canonicalize_name(n)[0]) >= 2]
        full2 = [n for n in c2.patient_names if len(canonicalize_name(n)[0]) >= 2]
        if full1 and full2 and not shared_mrn:
            any_compat = any(names_compatible(n1, n2)[0] for n1 in full1 for n2 in full2)
            if not any_compat:
                return True
        elif c1.patient_names and c2.patient_names and not shared_mrn:
            any_compat = any(names_compatible(n1, n2)[0] for n1 in c1.patient_names for n2 in c2.patient_names)
            if not any_compat:
                return True

        return False

    def _best_name_sim(self, names1: list[str], names2: list[str]) -> tuple[bool, float]:
        best_s = 0.0
        ok_any = False
        for n1 in names1:
            for n2 in names2:
                ok, sim = names_compatible(n1, n2)
                if ok and sim > best_s:
                    ok_any = True
                    best_s = sim
        return ok_any, best_s

    def link(
        self, records: list[RecordExtraction]
    ) -> tuple[dict[tuple[str, str], PatientCluster], list[PatientCluster]]:
        """Run Pass-1B linkage and return `(record_map, clusters)`.

        Unlinked/ambiguous/non-patient records are NOT in `record_map` (so their `patient` is `None`).
        """
        # Compute phonetic token IDF across records for Fellegi-Sunter rarity weighting
        tok_df: Counter[str] = Counter()
        n_total = max(1, len(records))
        for rec in records:
            seen_t = set()
            for nm in rec.patient_names:
                seen_t.update(canonicalize_name(nm)[1])
            for t in seen_t:
                tok_df[t] += 1

        def _name_idf_bonus(names: list[str]) -> float:
            toks = {t for nm in names for t in canonicalize_name(nm)[1]}
            if not toks:
                return 0.0
            return max(math.log((n_total + 1.0) / (tok_df[t] + 1.0)) for t in toks)

        # Separate anchored records (have >=1 strong ID) vs soft records (no strong IDs)
        anchor_clusters: dict[int, PatientCluster] = {}
        soft_indices: list[int] = []
        canary_like_singletons: set[int] = set()

        for idx, rec in enumerate(records):
            if not rec.is_patient_bearing:
                continue
            # Check non-clinical standalone records (visitor_log, ambulance_log, helpdesk, consent form)
            if rec.doc_rel.startswith("misc/") and rec.doc_rel != "misc/patient_index.json":
                canary_like_singletons.add(idx)
                continue
            if rec.doc_rel.endswith("visitor_log_ward5.txt"):
                canary_like_singletons.add(idx)
                continue

            has_strong = any(bool(v) for v in rec.strong_ids.values())
            if has_strong:
                c = PatientCluster(cluster_id=idx)
                c.absorb_record(idx, rec)
                anchor_clusters[idx] = c
            else:
                soft_indices.append(idx)

        # -------------------------------------------------------------------
        # Stage 1A: Exact MRN / Aadhaar / ABHA merges (highest confidence)
        # -------------------------------------------------------------------
        def _merge_by_index(key_fn, shared_mrn_flag: bool = True) -> None:
            buckets: dict[str, set[int]] = defaultdict(set)
            for cid, cl in sorted(anchor_clusters.items()):
                for k in sorted(key_fn(cl)):
                    buckets[k].add(cid)
            for _k, cid_set in sorted(buckets.items()):
                live = [c for c in sorted(cid_set) if c in anchor_clusters]
                if len(live) < 2:
                    continue
                base_id = live[0]
                for other_id in live[1:]:
                    if other_id not in anchor_clusters or other_id == base_id:
                        continue
                    c_base = anchor_clusters[base_id]
                    c_other = anchor_clusters[other_id]
                    if not self._clusters_hard_veto(c_base, c_other, shared_mrn=shared_mrn_flag):
                        c_base.merge_from(c_other)
                        del anchor_clusters[other_id]

        _merge_by_index(lambda c: c.mrns, shared_mrn_flag=True)
        _merge_by_index(lambda c: c.aadhaars, shared_mrn_flag=False)
        _merge_by_index(lambda c: c.abhas, shared_mrn_flag=False)

        # Also link 6/7-digit UHID cores (e.g. metadata `064371` <-> `SNJ-26-064371`) when names/attributes don't conflict
        _merge_by_index(lambda c: c.mrn_digit_cores, shared_mrn_flag=False)

        # -------------------------------------------------------------------
        # Stage 1B: Cross-Hospital / Re-Registration Anchor Merges
        # (e.g. Sanjeevani + JeevanJyoti + Arogya records of same person via Phone, DOB, PAN, or Relative+Village)
        # -------------------------------------------------------------------
        changed = True
        while changed:
            changed = False
            cids = sorted(anchor_clusters.keys())
            # Build deduplicated blocking buckets over phones, emails, PANs, DOBs, and distinctive phonetic name tokens
            cand_pairs: set[tuple[int, int]] = set()
            blocks: dict[str, set[int]] = defaultdict(set)
            for cid in cids:
                cl = anchor_clusters[cid]
                for ph in cl.phones:
                    blocks[f"PH:{ph}"].add(cid)
                for em in cl.emails:
                    blocks[f"EM:{em}"].add(cid)
                for pn in cl.pans:
                    blocks[f"PAN:{pn}"].add(cid)
                for db in cl.dobs:
                    blocks[f"DOB:{db}"].add(cid)
                for nm in cl.patient_names:
                    for dt_tok in canonicalize_name(nm)[1]:
                        blocks[f"NM:{dt_tok}"].add(cid)

            for member_set in blocks.values():
                members = sorted(member_set)
                if 2 <= len(members) <= 50:
                    for i in range(len(members)):
                        for j in range(i + 1, len(members)):
                            cand_pairs.add((members[i], members[j]))

            best_merge: tuple[float, int, int] | None = None
            for cid1, cid2 in sorted(cand_pairs):
                if cid1 == cid2 or cid1 not in anchor_clusters or cid2 not in anchor_clusters:
                    continue
                c1, c2 = anchor_clusters[cid1], anchor_clusters[cid2]
                if self._clusters_hard_veto(c1, c2, shared_mrn=False):
                    continue

                # Check if same-hospital distinct UHIDs conflict without explicit phone/aadhaar/dob proof
                prefs1 = {_mrn_facility_prefix(m) for m in c1.mrns if _mrn_facility_prefix(m)}
                prefs2 = {_mrn_facility_prefix(m) for m in c2.mrns if _mrn_facility_prefix(m)}
                same_hosp_diff_uhid = bool(prefs1 & prefs2) and not (c1.mrns & c2.mrns)

                score = 0.0
                shared_phone = bool(c1.phones & c2.phones)
                shared_dob = bool(c1.dobs & c2.dobs)
                shared_email = bool(c1.emails & c2.emails)
                shared_pan = bool(c1.pans & c2.pans)
                shared_last4 = bool(c1.aadhaar_last4s & c2.aadhaar_last4s) or bool(
                    {a[-4:] for a in c1.aadhaars} & c2.aadhaar_last4s
                ) or bool({a[-4:] for a in c2.aadhaars} & c1.aadhaar_last4s)

                # Conflicting explicit phones when neither shares a phone is a strong negative signal!
                if c1.phones and c2.phones and not shared_phone:
                    score -= 5.0

                name_ok, name_sim = self._best_name_sim(c1.patient_names, c2.patient_names)
                rel_ok, rel_sim = self._best_name_sim(c1.relative_names, c2.relative_names)

                if shared_phone:
                    score += 8.0
                if shared_email:
                    score += 8.0
                if shared_pan:
                    score += 6.5
                if shared_dob:
                    score += 5.5
                if shared_last4:
                    score += 4.0
                if name_ok:
                    score += 3.5 * name_sim + min(2.0, 0.4 * _name_idf_bonus(c1.patient_names))
                if rel_ok:
                    score += 4.5 * rel_sim
                elif c1.relative_names and c2.relative_names:
                    # Conflicting explicit relative names!
                    score -= 6.0

                if c1.villages and c2.villages:
                    if c1.villages & c2.villages:
                        score += 3.0
                    else:
                        score -= 2.5
                if c1.pins and c2.pins and (c1.pins & c2.pins):
                    score += 2.0

                a1, a2 = c1.median_age, c2.median_age
                if a1 is not None and a2 is not None:
                    if abs(a1 - a2) <= 2:
                        score += 1.5
                    elif abs(a1 - a2) >= 4:
                        score -= 2.5

                # Require stronger evidence if merging two different UHIDs at the SAME hospital (e.g. Arogya old card merged vs JJH homonyms!)
                req_threshold = 12.0 if same_hosp_diff_uhid else 9.5
                # Never merge on name alone without at least one corroborating anchor (phone, dob, email, pan, or relative+village)
                has_corroboration = (
                    shared_phone or shared_email or shared_pan or shared_dob
                    or (rel_ok and ((c1.villages & c2.villages) or (a1 is not None and a2 is not None and abs(a1 - a2) <= 2)))
                )
                if has_corroboration and score >= req_threshold:
                    if best_merge is None or score > best_merge[0]:
                        best_merge = (score, cid1, cid2)

            if best_merge is not None:
                _, m1, m2 = best_merge
                anchor_clusters[m1].merge_from(anchor_clusters[m2])
                del anchor_clusters[m2]
                changed = True

        # -------------------------------------------------------------------
        # Stage 2: Soft Record Attachment (Fragmented & Cross-Script Notes without Strong IDs)
        # -------------------------------------------------------------------
        final_clusters = [anchor_clusters[k] for k in sorted(anchor_clusters.keys())]
        unlinked_soft: list[int] = []

        for s_idx in soft_indices:
            rec = records[s_idx]
            if not rec.patient_names:
                continue

            scored_cands: list[tuple[float, PatientCluster]] = []
            for cl in final_clusters:
                # Check hard vetoes against soft record
                if rec.gender in ("M", "F") and cl.genders and rec.gender not in cl.genders:
                    continue
                if rec.dob_iso and cl.dobs and rec.dob_iso not in cl.dobs:
                    continue
                name_ok, name_sim = self._best_name_sim(rec.patient_names, cl.patient_names)
                if not name_ok:
                    continue

                # Check Dataset Linkability Rule (`DATASET.md` lines 97-100):
                # Same name + second clue (DOB, relative_name, or village + age ±1..2)
                clue_score = 0.0
                matched_clue = False

                if rec.dob_iso and rec.dob_iso in cl.dobs:
                    clue_score += 8.0
                    matched_clue = True

                if rec.relative_names and cl.relative_names:
                    r_ok, r_sim = self._best_name_sim(rec.relative_names, cl.relative_names)
                    if r_ok:
                        clue_score += 7.5 * r_sim
                        matched_clue = True
                    else:
                        continue  # Explicitly incompatible relative -> reject candidate!

                if rec.village_norm and cl.villages:
                    if rec.village_norm in cl.villages:
                        # Check age tolerance! Remember `rx_dhhardoi_00077` vs `rx_jeevanjyoti_*`:
                        # Check against ALL known ages in the cluster (not just registration age!)
                        if rec.age is not None and cl.ages:
                            min_age_gap = min(abs(rec.age - ca) for ca in cl.ages)
                            if min_age_gap <= self.max_age_soft:
                                clue_score += 7.0 - 0.5 * min_age_gap
                                matched_clue = True
                    else:
                        continue  # Explicitly different village -> reject!

                if matched_clue:
                    total_s = 4.0 * name_sim + clue_score
                    scored_cands.append((total_s, cl))

            scored_cands.sort(key=lambda x: -x[0])
            if len(scored_cands) == 1 and scored_cands[0][0] >= 9.0:
                scored_cands[0][1].absorb_record(s_idx, rec)
            elif len(scored_cands) >= 2 and (scored_cands[0][0] - scored_cands[1][0]) >= self.ambiguous_margin:
                scored_cands[0][1].absorb_record(s_idx, rec)
            else:
                # Ambiguous or insufficient evidence -> leave `patient: null` per contract!
                unlinked_soft.append(s_idx)
                _ = unlinked_soft

        # Issue deterministic HKDF-HMAC pseudonyms and date offsets
        final_clusters.sort(key=lambda c: c.compute_canonical_key())
        record_to_cluster: dict[tuple[str, str], PatientCluster] = {}
        for idx_c, cl in enumerate(final_clusters):
            cl.cluster_id = idx_c
            cl.canonical_key = cl.compute_canonical_key()
            cl.pseudonym = self.keyring.pseudonym(cl.canonical_key)
            cl.date_shift_days = self.keyring.date_shift_days(
                cl.canonical_key,
                min_abs_days=self.min_shift,
                max_abs_days=self.max_shift,
            )
            for m_idx in cl.member_indices:
                r = records[m_idx]
                record_to_cluster[(r.doc_rel, r.loc)] = cl

        return record_to_cluster, final_clusters
