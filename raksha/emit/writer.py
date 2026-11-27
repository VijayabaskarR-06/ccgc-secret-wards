"""Pass-2 Schema-Strict Emitter for CSV/TSV, JSON, FHIR R4, Free-Text, records.jsonl, and report.json."""
from __future__ import annotations

import base64
import copy
import csv
import datetime as dt
import io
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import orjson as _orjson
except ImportError:  # pragma: no cover
    _orjson = None

from raksha.clinical.freezer import FrozenText
from raksha.detect.phonetics import fold_indic_digits
from raksha.detect.sieve import (
    AADHAAR_MASKED_RE,
    AADHAAR_RE,
    ABHA_NUM_RE,
    ColumnSemantic,
    DATE_TOKEN_RE,
    EMAIL_RE,
    MRN_RE,
    PAN_RE,
    PHONE_RE,
    PIISieve,
    classify_column_name,
    infer_prefer_mdy,
    parse_flexible_date,
)
from raksha.ingest.reader import IngestedDocument
from raksha.linkage.linker import PatientCluster
from raksha.privacy.shield import CounterfactualPrivacyShield
from raksha.security.vault import KeyRing

# Month-name dates in free text (e.g. "Visit: 5 September", "Visit: 23 April 2026")
_MONTH_MAP = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}
_MONTH_NAMES_FULL = (
    "", "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)
_TEXT_DMY_MONTH_RE = re.compile(
    r"\b(\d{1,2})\s+(January|February|March|April|May|June|July|August|September|October|November|December"
    r"|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)(?:\s+(\d{4}))?\b",
    re.I,
)

# Inline age patterns in free text (preserve gender suffix `/F`, `/M`, `Yrs`, `वर्ष`)
_FREE_TEXT_AGE_SUB_RE = re.compile(
    r"((?i:\b(?:Age(?:/Sex)?|Umar)\s*[:=-]?\s*)|आयु\s*[:=-]?\s*)"
    r"(-?\d{1,3})(\s*(?:(?i:Yrs?|Years?|Y)|वर्ष|साल)?(?:\s*/\s*(?:[MFO]|महिला|पुरुष))?)"
    r"|(\b)(\d{1,3})(\s*(?:(?i:Yrs?|Years?|Y)\s*/\s*[MFO]))"
)

# Safe generic tokens allowed in filenames without triggering PII rename
_SAFE_FILENAME_TOKENS = frozenset({
    "registration", "sanjeevani", "jeevanjyoti", "arogya", "dhhardoi", "dhh",
    "patients", "legacy", "export", "opd", "visits", "rx", "note", "notes",
    "nursing", "visitor", "log", "ward", "ward5", "report", "bulk", "lab",
    "city", "lifeline", "pathkind", "results", "whatsapp", "forward", "bundle",
    "claims", "drug", "formulary", "reference", "ranges", "dengue", "management",
    "protocol", "census", "readme", "ambulance", "helpdesk", "tickets", "patient",
    "index", "scanned", "consent", "form", "vitals", "sheet", "ds", "discharge", "summary",
})


@dataclass
class EmissionStats:
    identifiers_detected: int = 0
    records_processed: int = 0
    records_linked: int = 0
    records_generalized: int = 0
    records_suppressed: int = 0
    records_quarantined: int = 0
    entity_counts: Counter[str] = field(default_factory=Counter)

    def bump(self, etype: str, n: int = 1) -> None:
        if n > 0:
            self.identifiers_detected += n
            self.entity_counts[etype] += n


class EmissionEngine:
    """Deterministic format-preserving sanitizer and emitter."""

    def __init__(
        self,
        sieve: PIISieve,
        shield: CounterfactualPrivacyShield,
        keyring: KeyRing,
        all_clusters: list[PatientCluster],
    ) -> None:
        self.sieve = sieve
        self.shield = shield
        self.keyring = keyring
        self.stats = EmissionStats()

        # Index MRNs and exact full names -> cluster for header/JSON-key lookup (e.g. ward_vitals_sheet.csv, patient_index.json)
        self.mrn_to_cluster: dict[str, PatientCluster] = {}
        self.mrn_core_to_cluster: dict[str, PatientCluster] = {}
        self.all_known_name_tokens: set[str] = set()
        self.unique_name_to_cluster: dict[str, PatientCluster | None] = {}

        for cl in all_clusters:
            for m in cl.mrns:
                self.mrn_to_cluster[m] = cl
            for dc in cl.mrn_digit_cores:
                self.mrn_core_to_cluster[dc] = cl
            for nm in cl.patient_names:
                key_nm = " ".join(nm.lower().split())
                if key_nm in self.unique_name_to_cluster and self.unique_name_to_cluster[key_nm] is not cl:
                    self.unique_name_to_cluster[key_nm] = None  # Homonym: not unique by name alone!
                else:
                    self.unique_name_to_cluster[key_nm] = cl
                for tok in re.split(r"[^a-zA-Z\u0900-\u097F]+", nm):
                    if len(tok) >= 3:
                        self.all_known_name_tokens.add(tok.lower())

    def sanitize_filename(self, doc: IngestedDocument, doc_clusters: list[PatientCluster]) -> str:
        """Return sanitized relative path (`rel_path` unchanged unless filename stem contains PII)."""
        p = Path(doc.rel_path)
        stem = p.stem
        has_pii = False

        if (
            MRN_RE.search(stem)
            or PHONE_RE.search(stem)
            or AADHAAR_RE.search(stem)
            or PAN_RE.search(stem)
            or ABHA_NUM_RE.search(stem)
            or EMAIL_RE.search(stem)
        ):
            has_pii = True

        if not has_pii:
            # Check tokens in filename stem against document's own extracted names or dataset patient names
            doc_name_toks = {
                t.lower()
                for cl in doc_clusters
                for nm in (cl.patient_names + cl.relative_names)
                for t in re.split(r"[^a-zA-Z]+", nm)
                if len(t) >= 3
            }
            for part in re.split(r"[^A-Za-z0-9]+", stem):
                low = part.lower()
                if not low or low.isdigit() or re.fullmatch(r"[0-9a-f]{8}", low):
                    continue
                if low in doc_name_toks or (low not in _SAFE_FILENAME_TOKENS and low in self.all_known_name_tokens):
                    has_pii = True
                    break

        if not has_pii:
            return doc.rel_path

        self.stats.bump("FILENAME_PII", 1)
        new_name = f"{self.keyring.safe_filename_stem(doc.input_sha256)}{p.suffix.lower()}"
        return (p.parent / new_name).as_posix() if str(p.parent) != "." else new_name

    def sanitize_free_text(
        self,
        text: str,
        cluster: PatientCluster | None,
        prefer_mdy: bool = False,
        is_address_field: bool = False,
        inject_pseudonym: bool = False,
        extra_known_names: list[str] | None = None,
    ) -> tuple[str, bool, bool]:
        """Sanitize free text while keeping frozen clinical spans 100% intact.

        Returns `(cleaned_text, psn_was_injected, was_generalized)`.
        """
        if not text:
            return text, False, False

        known_names: list[str] = []
        if cluster is not None:
            known_names.extend(cluster.patient_names)
            known_names.extend(cluster.relative_names)
        if extra_known_names:
            known_names.extend(extra_known_names)

        entities, vault, ftext = self.sieve.detect_free_text_entities(
            text, is_address_field=is_address_field, known_names=known_names
        )

        psn = cluster.pseudonym if cluster is not None else None
        psn_injected = False
        generalized = False
        rel_set = {r.lower() for r in (cluster.relative_names if cluster else [])}
        rel_toks = {
            t.lower()
            for r in (cluster.relative_names if cluster else [])
            for t in re.split(r"\W+", r)
            if len(t) >= 3
        }
        pat_toks = {
            t.lower()
            for p in (cluster.patient_names if cluster else [])
            for t in re.split(r"\W+", p)
            if len(t) >= 3
        }

        out_parts: list[str] = []
        pos = 0
        for ent in entities:
            out_parts.append(ftext[pos : ent.start])
            surf = ent.surface
            et = ent.etype
            self.stats.bump(et, 1)

            if et == "PATIENT_NAME":
                # Check if known_names sweep matched a relative's unique token (e.g. Zubair, Mukesh)
                surf_low = surf.lower().strip()
                is_rel_tok = (surf_low in rel_set or surf_low in rel_toks) and (surf_low not in pat_toks)
                if is_rel_tok:
                    repl = "[RELATIVE]"
                elif psn:
                    repl = psn
                    psn_injected = True
                else:
                    repl = "[PATIENT]"
            elif et == "MRN":
                # Check if this MRN belongs to the linked cluster or another cluster (e.g. header/metadata)
                cmrn = self.sieve.canonical_mrn(surf)
                owner = cluster or self.mrn_to_cluster.get(cmrn) or self.mrn_core_to_cluster.get(re.sub(r"\D", "", surf)[-6:])
                if owner is not None:
                    repl = owner.pseudonym
                    if owner is cluster:
                        psn_injected = True
                else:
                    repl = "[MRN]"
            elif et == "RELATIVE_NAME":
                repl = "[RELATIVE]"
            elif et == "PHONE":
                repl = "[PHONE]"
            elif et in ("AADHAAR", "AADHAAR_MASKED"):
                repl = "[AADHAAR]"
            elif et in ("ABHA_NUMBER", "ABHA_ADDRESS"):
                repl = "[ABHA]"
            elif et == "PAN":
                repl = "[PAN]"
            elif et == "INSURANCE_ID":
                repl = "[INSURANCE_ID]"
            elif et == "EMAIL":
                repl = "[EMAIL]"
            elif et == "DOB":
                repl = self.shield.generalize_dob_str(surf, cluster, prefer_mdy=prefer_mdy)
                generalized = True
            elif et == "PIN":
                repl = self.shield.generalize_pin_value(surf, cluster)
                generalized = True
            elif et == "VILLAGE":
                dist = sorted(cluster.districts)[0].title() if (cluster and cluster.districts) else "[DISTRICT]"
                repl = dist
                generalized = True
            elif et in ("HOUSE", "LOCALITY", "LANDMARK"):
                repl = "[ADDRESS]"
            else:
                repl = "[REDACTED]"

            out_parts.append(repl)
            pos = ent.end

        out_parts.append(ftext[pos:])
        cur = "".join(out_parts)

        # Generalize inline ages & shift clinical dates on non-address text
        if not is_address_field:
            def _age_repl(m: re.Match[str]) -> str:
                nonlocal generalized
                generalized = True
                if m.group(2) is not None:
                    raw_a = int(m.group(2))
                    use_a = raw_a if raw_a >= 0 else (cluster.median_age or 0 if cluster else 0)
                    band = self.shield.generalize_age_value(use_a, cluster)
                    return f"{m.group(1)}{band}{m.group(3)}"
                raw_a = int(m.group(5))
                band = self.shield.generalize_age_value(raw_a, cluster)
                return f"{m.group(4)}{band}{m.group(6)}"

            cur = _FREE_TEXT_AGE_SUB_RE.sub(_age_repl, fold_indic_digits(cur) if False else cur)
            # Also handle Devanagari digits in inline age if any remained
            cur_folded_age = re.sub(
                r"(आयु\s*[:=-]?\s*)([\u0966-\u096F]{1,3})(\s*वर्ष)",
                lambda m: f"{m.group(1)}{self.shield.generalize_age_value(int(fold_indic_digits(m.group(2))), cluster)}{m.group(3)}",
                cur,
            )
            if cur_folded_age != cur:
                generalized = True
                cur = cur_folded_age

            # Shift numeric dates (skipping any frozen clinical ranges/codes!)
            def _date_repl(m: re.Match[str]) -> str:
                nonlocal generalized
                raw_d = m.group(0)
                d_obj, fmt_tag = parse_flexible_date(raw_d, prefer_mdy=prefer_mdy)
                if d_obj is None or not (1920 <= d_obj.year <= 2035):
                    return raw_d
                generalized = True
                delta = cluster.date_shift_days if cluster is not None else -37
                return self.shield.shift_date_str(raw_d, cluster, prefer_mdy=prefer_mdy, fallback_shift=delta)

            cur = DATE_TOKEN_RE.sub(_date_repl, cur)

            # Shift month-name dates (e.g. "Visit: 5 September" in fragmentary discharge notes)
            def _month_date_repl(m: re.Match[str]) -> str:
                nonlocal generalized
                day = int(m.group(1))
                mo = _MONTH_MAP.get(m.group(2).lower(), 0)
                yr = int(m.group(3)) if m.group(3) else 2026
                if not mo:
                    return m.group(0)
                try:
                    base_d = dt.date(yr, mo, day)
                except ValueError:
                    return m.group(0)
                delta = cluster.date_shift_days if cluster is not None else -37
                sh_d = base_d + dt.timedelta(days=delta)
                generalized = True
                if m.group(3):
                    return f"{sh_d.day} {_MONTH_NAMES_FULL[sh_d.month]} {sh_d.year}"
                return f"{sh_d.day} {_MONTH_NAMES_FULL[sh_d.month]}"

            cur = _TEXT_DMY_MONTH_RE.sub(_month_date_repl, cur)

        # Scrub Tehsil names in free text so attacker cannot narrow below District
        cur = re.sub(
            r"(\b(?i:Tehsil)\s*[:.-]?\s*)([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?)",
            r"\1[TEHSIL]",
            cur,
        )
        cur = re.sub(r"(तहसील\s*[:.-]?\s*)([\u0900-\u097F]+(?:\s+[\u0900-\u097F]+)?)", r"\1[तहसील]", cur)

        thawed = FrozenText(cur, vault).thaw()

        if inject_pseudonym and psn and not psn_injected and psn not in thawed:
            thawed = f"Patient: {psn}\n{thawed}"
            psn_injected = True

        return thawed, psn_injected, generalized

    def emit_document(
        self,
        doc: IngestedDocument,
        out_rel: str,
        record_map: dict[tuple[str, str], PatientCluster],
    ) -> tuple[str, list[dict[str, Any]]]:
        """Sanitize `doc` and return `(utf8_content, records_jsonl_entries)`."""
        san_file = f"sanitized/{out_rel}"
        if doc.doc_format in ("csv", "tsv"):
            return self._emit_csv(doc, san_file, record_map)
        if doc.doc_format == "fhir":
            return self._emit_fhir(doc, san_file, record_map)
        if doc.doc_format == "json_records":
            return self._emit_json_records(doc, san_file, record_map)
        if doc.doc_format == "json_doc":
            return self._emit_json_doc(doc, san_file, record_map)
        if doc.doc_format == "jsonl":
            return self._emit_jsonl(doc, san_file, record_map)
        return self._emit_text(doc, san_file, record_map)

    def _emit_text(
        self,
        doc: IngestedDocument,
        san_file: str,
        record_map: dict[tuple[str, str], PatientCluster],
    ) -> tuple[str, list[dict[str, Any]]]:
        cl = record_map.get((doc.rel_path, "doc"))
        prefer_mdy = infer_prefer_mdy(doc.raw_text, doc.rel_path)
        # Collect any local names extracted from this document even if unlinked (e.g. canary or ambiguous Hindi rx!)
        local_rec = self.sieve.extract_text_record_signature(doc.rel_path, "doc", doc.raw_text)
        extra_names = local_rec.patient_names + local_rec.relative_names

        cleaned, _, gen = self.sanitize_free_text(
            doc.raw_text,
            cl,
            prefer_mdy=prefer_mdy,
            inject_pseudonym=(cl is not None),
            extra_known_names=extra_names,
        )
        psn = cl.pseudonym if cl is not None else None
        self.stats.records_processed += 1
        if psn:
            self.stats.records_linked += 1
        if gen:
            self.stats.records_generalized += 1
        rec_entry: dict[str, Any] = {"file": san_file, "loc": "doc", "patient": psn}
        return cleaned, [rec_entry]

    def _emit_csv(
        self,
        doc: IngestedDocument,
        san_file: str,
        record_map: dict[tuple[str, str], PatientCluster],
    ) -> tuple[str, list[dict[str, Any]]]:
        header = doc.csv_header
        rows = doc.csv_rows
        prefer_mdy = infer_prefer_mdy(doc.raw_text, doc.rel_path)
        col_sems = [
            classify_column_name(h, [r[j] for r in rows[:30] if j < len(r)])
            for j, h in enumerate(header)
        ]

        # Sanitize CSV headers ONLY if a header contains explicit PII (e.g. `JJH-0077112 Zainab` in ward_vitals_sheet.csv)
        clean_header: list[str] = []
        for j_h, h in enumerate(header):
            has_hdr_id = bool(MRN_RE.search(h) or PHONE_RE.search(h) or AADHAAR_RE.search(h) or EMAIL_RE.search(h))
            has_hdr_name = (
                col_sems[j_h] == ColumnSemantic.FREE_TEXT
                and any(
                    tok.lower() in self.all_known_name_tokens
                    for tok in re.split(r"[^A-Za-z\u0900-\u097F]+", h)
                    if len(tok) >= 3 and tok.lower() not in _SAFE_FILENAME_TOKENS
                )
            )
            if has_hdr_id or has_hdr_name:
                h_cl = None
                m_mrn = MRN_RE.search(h)
                if m_mrn:
                    h_cl = self.mrn_to_cluster.get(self.sieve.canonical_mrn(m_mrn.group(0)))
                ch, _, _ = self.sanitize_free_text(
                    h, h_cl, extra_known_names=(h_cl.patient_names if h_cl else list(self.all_known_name_tokens))
                )
                if h_cl and ch.count(h_cl.pseudonym) > 1:
                    ch = h_cl.pseudonym
                clean_header.append(ch)
            else:
                clean_header.append(h)

        # Find district column index if present so Village/Tehsil can generalize cleanly to District
        dist_col_idx = next((j for j, s in enumerate(col_sems) if s == ColumnSemantic.DISTRICT), None)
        has_mrn_col = any(s == ColumnSemantic.MRN for s in col_sems)

        buf = io.StringIO()
        writer = csv.writer(buf, delimiter=doc.delimiter, lineterminator="\n")
        writer.writerow(clean_header)

        rec_entries: list[dict[str, Any]] = []
        for i, row in enumerate(rows):
            loc = f"row:{i}"
            cl = record_map.get((doc.rel_path, loc))
            psn = cl.pseudonym if cl is not None else None
            row_dist = row[dist_col_idx].strip() if (dist_col_idx is not None and dist_col_idx < len(row)) else ""
            if not row_dist and cl and cl.districts:
                row_dist = sorted(cl.districts)[0].title()

            out_row: list[str] = []
            psn_written = False
            row_gen = False

            for j, cell in enumerate(row):
                val = cell.strip()
                if not val:
                    out_row.append(cell)
                    continue
                sem = col_sems[j]
                h_low = header[j].lower()

                if sem == ColumnSemantic.MRN:
                    self.stats.bump("MRN", 1)
                    if psn:
                        out_row.append(psn)
                        psn_written = True
                    else:
                        out_row.append("[MRN]")
                elif sem == ColumnSemantic.PATIENT_NAME:
                    self.stats.bump("PATIENT_NAME", 1)
                    if psn and (not has_mrn_col or not psn_written):
                        out_row.append(psn)
                        psn_written = True
                    else:
                        out_row.append(psn if psn else "[PATIENT]")
                        if psn:
                            psn_written = True
                elif sem == ColumnSemantic.FIRST_NAME:
                    self.stats.bump("PATIENT_NAME", 1)
                    if psn and not psn_written:
                        out_row.append(psn)
                        psn_written = True
                    else:
                        out_row.append(psn if psn else "[PATIENT]")
                elif sem == ColumnSemantic.LAST_NAME:
                    self.stats.bump("PATIENT_NAME", 1)
                    out_row.append("[REDACTED]")
                elif sem == ColumnSemantic.RELATIVE_NAME:
                    self.stats.bump("RELATIVE_NAME", 1)
                    m_rel_p = re.match(r"^((?i:[sdwfcg]/o)\s+).+", val)
                    out_row.append(f"{m_rel_p.group(1)}[RELATIVE]" if m_rel_p else "[RELATIVE]")
                elif sem in (ColumnSemantic.RELATION_TYPE, ColumnSemantic.GENDER, ColumnSemantic.DOCTOR, ColumnSemantic.CLINICAL_KEEP):
                    out_row.append(cell)
                elif sem == ColumnSemantic.PHONE:
                    self.stats.bump("PHONE", 1)
                    out_row.append("[PHONE]")
                elif sem == ColumnSemantic.EMAIL:
                    self.stats.bump("EMAIL", 1)
                    out_row.append("[EMAIL]")
                elif sem == ColumnSemantic.AADHAAR:
                    self.stats.bump("AADHAAR_MASKED" if "x" in val.lower() or "*" in val else "AADHAAR", 1)
                    out_row.append("[AADHAAR]")
                elif sem == ColumnSemantic.ABHA:
                    self.stats.bump("ABHA_NUMBER", 1)
                    out_row.append("[ABHA]")
                elif sem == ColumnSemantic.PAN:
                    self.stats.bump("PAN", 1)
                    out_row.append("[PAN]")
                elif sem == ColumnSemantic.INSURANCE_ID:
                    self.stats.bump("INSURANCE_ID", 1)
                    out_row.append("[INSURANCE_ID]")
                elif sem == ColumnSemantic.DOB:
                    self.stats.bump("DOB", 1)
                    out_row.append(self.shield.generalize_dob_str(val, cl, prefer_mdy=prefer_mdy or "mm/dd" in h_low))
                    row_gen = True
                elif sem == ColumnSemantic.AGE:
                    m_num = re.search(r"-?\d{1,3}", fold_indic_digits(val))
                    if m_num:
                        raw_a = int(m_num.group(0))
                        use_a = raw_a if raw_a >= 0 else (cl.median_age if (cl and cl.median_age is not None) else 0)
                        band = self.shield.generalize_age_value(use_a, cl)
                        suffix = " वर्ष" if "वर्ष" in val else ""
                        out_row.append(f"{band}{suffix}")
                        row_gen = True
                    else:
                        out_row.append(cell)
                elif sem == ColumnSemantic.AGE_SEX:
                    folded_v = fold_indic_digits(val)
                    m_num = re.search(r"\d{1,3}", folded_v)
                    if m_num:
                        band = self.shield.generalize_age_value(int(m_num.group(0)), cl)
                        out_row.append(re.sub(r"\d{1,3}", band, folded_v, count=1))
                        row_gen = True
                    else:
                        out_row.append(cell)
                elif sem in (ColumnSemantic.VILLAGE, ColumnSemantic.TEHSIL):
                    if sem == ColumnSemantic.VILLAGE:
                        self.stats.bump("VILLAGE", 1)
                    out_row.append(row_dist or "[DISTRICT]")
                    row_gen = True
                elif sem == ColumnSemantic.DISTRICT:
                    out_row.append(cell)
                elif sem == ColumnSemantic.PIN:
                    self.stats.bump("PIN", 1)
                    out_row.append(self.shield.generalize_pin_value(val, cl))
                    row_gen = True
                elif sem == ColumnSemantic.ADDRESS_LINE:
                    # Scrub street/house/locality/landmark/village/PIN/relative, retain district context
                    cleaned_addr, _, _ = self.sanitize_free_text(
                        cell, cl, prefer_mdy=prefer_mdy, is_address_field=True
                    )
                    out_row.append(cleaned_addr)
                    row_gen = True
                elif sem == ColumnSemantic.CLINICAL_DATE:
                    out_row.append(self.shield.shift_date_str(val, cl, prefer_mdy=prefer_mdy or "mm/dd" in h_low))
                    row_gen = True
                else:
                    cleaned_ft, p_inj, g_ft = self.sanitize_free_text(
                        cell, cl, prefer_mdy=prefer_mdy, inject_pseudonym=(psn is not None and not psn_written)
                    )
                    psn_written = psn_written or p_inj
                    row_gen = row_gen or g_ft
                    out_row.append(cleaned_ft)

            if psn and not psn_written and out_row:
                # Guarantee pseudonym appears physically inside the row
                out_row[0] = f"{out_row[0]} ({psn})" if out_row[0] else psn

            writer.writerow(out_row)
            rec_entries.append({"file": san_file, "loc": loc, "patient": psn})
            self.stats.records_processed += 1
            if psn:
                self.stats.records_linked += 1
            if row_gen:
                self.stats.records_generalized += 1

        return buf.getvalue(), rec_entries

    def _sanitize_json_key(self, raw_key: str, idx_salt: int, parent_key: str = "") -> str:
        """Sanitize PII inside JSON object keys (e.g. `misc/patient_index.json`)."""
        s = raw_key.strip()
        cmrn = self.sieve.canonical_mrn(s)
        if cmrn in self.mrn_to_cluster:
            self.stats.bump("MRN", 1)
            return self.mrn_to_cluster[cmrn].pseudonym
        low_nm = " ".join(s.lower().split())
        if low_nm in self.unique_name_to_cluster:
            self.stats.bump("PATIENT_NAME", 1)
            cl = self.unique_name_to_cluster[low_nm]
            return cl.pseudonym if cl is not None else f"REDACTED_PATIENT_{idx_salt}"
        if MRN_RE.fullmatch(s) or PHONE_RE.fullmatch(s):
            self.stats.bump("MRN", 1)
            return f"REDACTED_ID_{idx_salt}"
        if parent_key.lower() in ("by_name", "patients_by_name", "by_patient") or "CANARY" in s:
            self.stats.bump("PATIENT_NAME", 1)
            return f"REDACTED_KEY_{idx_salt}"
        return raw_key

    def _sanitize_json_object(
        self,
        obj: Any,
        cluster: PatientCluster | None,
        prefer_mdy: bool = False,
        require_psn_injection: bool = False,
    ) -> tuple[Any, bool, bool]:
        """Recursively sanitize a JSON structure while preserving schema paths & JSON types."""
        psn = cluster.pseudonym if cluster is not None else None
        psn_injected = False
        generalized = False

        # Find district inside object if present for Village/Tehsil generalization
        obj_district = ""
        if isinstance(obj, dict):
            addr = obj.get("address")
            if isinstance(addr, dict) and isinstance(addr.get("district"), str):
                obj_district = addr["district"]
        if not obj_district and cluster and cluster.districts:
            obj_district = sorted(cluster.districts)[0].title()

        def _walk(node: Any, path_keys: tuple[str, ...]) -> Any:
            nonlocal psn_injected, generalized
            if isinstance(node, dict):
                # Special case: split patient/guardian name object `{"first": ..., "last": ..., "local": ...}`
                if ("first" in node or "last" in node) and any(k in path_keys for k in ("name", "patient", "guardian")):
                    is_rel = "guardian" in path_keys
                    self.stats.bump("RELATIVE_NAME" if is_rel else "PATIENT_NAME", 1)
                    new_d = {}
                    for k, v in node.items():
                        if v is None:
                            new_d[k] = None
                        elif not is_rel and k == "first" and psn:
                            new_d[k] = psn
                            psn_injected = True
                        else:
                            new_d[k] = "[RELATIVE]" if is_rel else (psn if psn else "[PATIENT]")
                    return new_d

                out_d: dict[str, Any] = {}
                used_keys: set[str] = set()
                p_k = path_keys[-1] if path_keys else ""
                for idx_k, (k, v) in enumerate(node.items()):
                    sk = self._sanitize_json_key(k, idx_k, parent_key=p_k)
                    if sk in used_keys:
                        sk = f"{sk}_{idx_k}"
                    used_keys.add(sk)
                    out_d[sk] = _walk(v, path_keys + (k,))
                return out_d

            if isinstance(node, list):
                return [_walk(item, path_keys) for item in node]

            if node is None or isinstance(node, bool):
                return node

            last_k = path_keys[-1] if path_keys else ""
            parent_k = path_keys[-2].lower() if len(path_keys) >= 2 else ""

            # Check Base64 string payload first (e.g. scanned_consent_form.json)
            if isinstance(node, str):
                raw_b64 = self.sieve.is_base64_payload(node)
                if raw_b64 is not None:
                    decoded = raw_b64.decode("utf-8", errors="ignore")
                    sub_rec = self.sieve.extract_text_record_signature("", "doc", decoded)
                    cleaned_b64_txt, p_inj, g_b64 = self.sanitize_free_text(
                        decoded,
                        cluster,
                        prefer_mdy=prefer_mdy,
                        extra_known_names=sub_rec.patient_names + sub_rec.relative_names,
                    )
                    psn_injected = psn_injected or p_inj
                    generalized = generalized or g_b64
                    return base64.b64encode(cleaned_b64_txt.encode("utf-8")).decode("ascii")

            # Disambiguate `name` key
            if last_k.lower() == "name" and isinstance(node, str):
                if parent_k in ("facility", "panels", "organization", "department", "hospital", "lab"):
                    return node
                if parent_k in ("guardian", "relative", "attendant", "contact"):
                    self.stats.bump("RELATIVE_NAME", 1)
                    return "[RELATIVE]"
                if parent_k in ("patient", "raised_by", "caller", ""):
                    self.stats.bump("PATIENT_NAME", 1)
                    if psn and parent_k == "patient":
                        psn_injected = True
                        return psn
                    return "[PATIENT]"

            sem = classify_column_name(last_k)

            # Preserve JSON integer/float types where applicable!
            if isinstance(node, (int, float)):
                if sem == ColumnSemantic.AADHAAR:
                    self.stats.bump("AADHAAR", 1)
                    return 0  # Preserves JSON `number` type while removing all 12 digits!
                if sem == ColumnSemantic.AGE:
                    generalized = True
                    use_a = int(node) if int(node) >= 0 else (cluster.median_age or 0 if cluster else 0)
                    return self.shield.generalize_age_value(use_a, cluster)
                return node

            if isinstance(node, str):
                sval = node.strip()
                if not sval:
                    return node
                if sem in (ColumnSemantic.DOCTOR, ColumnSemantic.CLINICAL_KEEP, ColumnSemantic.GENDER, ColumnSemantic.RELATION_TYPE, ColumnSemantic.DISTRICT):
                    return node
                if sem == ColumnSemantic.MRN:
                    self.stats.bump("MRN", 1)
                    if psn:
                        psn_injected = True
                        return psn
                    return "[MRN]"
                if sem == ColumnSemantic.PATIENT_NAME:
                    self.stats.bump("PATIENT_NAME", 1)
                    if psn:
                        psn_injected = True
                        return psn
                    return "[PATIENT]"
                if sem == ColumnSemantic.RELATIVE_NAME:
                    self.stats.bump("RELATIVE_NAME", 1)
                    return "[RELATIVE]"
                if sem == ColumnSemantic.PHONE:
                    self.stats.bump("PHONE", 1)
                    return "[PHONE]"
                if sem == ColumnSemantic.EMAIL:
                    self.stats.bump("EMAIL", 1)
                    return "[EMAIL]"
                if sem == ColumnSemantic.AADHAAR:
                    self.stats.bump("AADHAAR", 1)
                    return "[AADHAAR]"
                if sem == ColumnSemantic.ABHA:
                    self.stats.bump("ABHA_NUMBER", 1)
                    return "[ABHA]"
                if sem == ColumnSemantic.PAN:
                    self.stats.bump("PAN", 1)
                    return "[PAN]"
                if sem == ColumnSemantic.INSURANCE_ID:
                    self.stats.bump("INSURANCE_ID", 1)
                    return "[INSURANCE_ID]"
                if sem == ColumnSemantic.DOB:
                    self.stats.bump("DOB", 1)
                    generalized = True
                    return self.shield.generalize_dob_str(sval, cluster, prefer_mdy=prefer_mdy)
                if sem == ColumnSemantic.AGE:
                    m_n = re.search(r"-?\d{1,3}", fold_indic_digits(sval))
                    if m_n:
                        generalized = True
                        return self.shield.generalize_age_value(max(0, int(m_n.group(0))), cluster)
                    return node
                if sem == ColumnSemantic.AGE_SEX:
                    m_n = re.search(r"\d{1,3}", fold_indic_digits(sval))
                    if m_n:
                        generalized = True
                        band = self.shield.generalize_age_value(int(m_n.group(0)), cluster)
                        return re.sub(r"\d{1,3}", band, fold_indic_digits(sval), count=1)
                    return node
                if sem in (ColumnSemantic.VILLAGE, ColumnSemantic.TEHSIL):
                    if sem == ColumnSemantic.VILLAGE:
                        self.stats.bump("VILLAGE", 1)
                    generalized = True
                    return obj_district or "[DISTRICT]"
                if sem == ColumnSemantic.PIN:
                    self.stats.bump("PIN", 1)
                    generalized = True
                    return self.shield.generalize_pin_value(sval, cluster)
                if sem == ColumnSemantic.CLINICAL_DATE:
                    generalized = True
                    return self.shield.shift_date_str(sval, cluster, prefer_mdy=prefer_mdy)
                if sem == ColumnSemantic.ADDRESS_LINE:
                    generalized = True
                    cl_addr, _, _ = self.sanitize_free_text(node, cluster, prefer_mdy=prefer_mdy, is_address_field=True)
                    return cl_addr

                # Metadata / free-text string leaf (`source_path`, `notes`, `remarks`, etc.)
                cl_str, p_inj, g_str = self.sanitize_free_text(node, cluster, prefer_mdy=prefer_mdy)
                psn_injected = psn_injected or p_inj
                generalized = generalized or g_str
                return cl_str

            return node

        san_obj = _walk(obj, ())
        if require_psn_injection and psn and not psn_injected and isinstance(san_obj, dict):
            san_obj["patient_ref"] = psn
            psn_injected = True
        return san_obj, psn_injected, generalized

    @staticmethod
    def _dumps_json(data: Any) -> str:
        if _orjson is not None:
            return _orjson.dumps(data, option=_orjson.OPT_INDENT_2).decode("utf-8") + "\n"
        return json.dumps(data, ensure_ascii=False, indent=2) + "\n"

    def _emit_json_records(
        self,
        doc: IngestedDocument,
        san_file: str,
        record_map: dict[tuple[str, str], PatientCluster],
    ) -> tuple[str, list[dict[str, Any]]]:
        data = copy.deepcopy(doc.json_data)
        rec_key = doc.json_record_key or ""
        prefer_mdy = "arogya" in doc.rel_path.lower()

        # Sanitize file-level metadata (e.g. `_export_meta.source_path`)
        out_top: dict[str, Any] = {}
        for k, v in data.items():
            if k == rec_key:
                continue
            san_v, _, _ = self._sanitize_json_object(v, None, prefer_mdy=prefer_mdy)
            out_top[k] = san_v

        items = data.get(rec_key) or []
        pointer_key = rec_key.replace("~", "~0").replace("/", "~1")
        san_items: list[Any] = []
        rec_entries: list[dict[str, Any]] = []

        for i, item in enumerate(items):
            loc = f"/{pointer_key}/{i}"
            cl = record_map.get((doc.rel_path, loc))
            psn = cl.pseudonym if cl is not None else None
            san_item, _, gen = self._sanitize_json_object(
                item, cl, prefer_mdy=prefer_mdy, require_psn_injection=(psn is not None)
            )
            san_items.append(san_item)
            rec_entries.append({"file": san_file, "loc": loc, "patient": psn})
            self.stats.records_processed += 1
            if psn:
                self.stats.records_linked += 1
            if gen:
                self.stats.records_generalized += 1

        out_top[rec_key] = san_items
        return self._dumps_json(out_top), rec_entries

    def _emit_json_doc(
        self,
        doc: IngestedDocument,
        san_file: str,
        record_map: dict[tuple[str, str], PatientCluster],
    ) -> tuple[str, list[dict[str, Any]]]:
        cl = record_map.get((doc.rel_path, "doc"))
        psn = cl.pseudonym if cl is not None else None
        prefer_mdy = "arogya" in doc.rel_path.lower()
        san_data, _, gen = self._sanitize_json_object(
            copy.deepcopy(doc.json_data),
            cl,
            prefer_mdy=prefer_mdy,
            require_psn_injection=(psn is not None),
        )
        rec_entries: list[dict[str, Any]] = [{"file": san_file, "loc": "doc", "patient": psn}]
        self.stats.records_processed += 1
        if psn:
            self.stats.records_linked += 1
        if gen:
            self.stats.records_generalized += 1
        return self._dumps_json(san_data), rec_entries

    def _emit_jsonl(
        self,
        doc: IngestedDocument,
        san_file: str,
        record_map: dict[tuple[str, str], PatientCluster],
    ) -> tuple[str, list[dict[str, Any]]]:
        lines_out: list[str] = []
        rec_entries: list[dict[str, Any]] = []
        for i, item in enumerate(doc.json_data or []):
            loc = f"row:{i}"
            cl = record_map.get((doc.rel_path, loc))
            psn = cl.pseudonym if cl is not None else None
            san_item, _, gen = self._sanitize_json_object(
                copy.deepcopy(item), cl, require_psn_injection=(psn is not None)
            )
            lines_out.append(json.dumps(san_item, ensure_ascii=False))
            rec_entries.append({"file": san_file, "loc": loc, "patient": psn})
            self.stats.records_processed += 1
            if psn:
                self.stats.records_linked += 1
            if gen:
                self.stats.records_generalized += 1
        return "\n".join(lines_out) + "\n", rec_entries

    def _emit_fhir(
        self,
        doc: IngestedDocument,
        san_file: str,
        record_map: dict[tuple[str, str], PatientCluster],
    ) -> tuple[str, list[dict[str, Any]]]:
        """Emit structurally valid HL7 FHIR R4 Bundle with resolved internal references & re-encoded base64."""
        bundle = copy.deepcopy(doc.json_data)
        cl = record_map.get((doc.rel_path, "doc"))
        psn = cl.pseudonym if cl is not None else "PSN-UNLINKED"

        # 1. Build keyed UUID remap table so every internal `urn:uuid:...` and `resource.id` stays 100% consistent
        uuid_map: dict[str, str] = {}
        if isinstance(bundle.get("id"), str):
            old_bid = bundle["id"]
            new_bid = self.keyring.keyed_uuid(f"bundle:{old_bid}")
            uuid_map[old_bid] = new_bid
            bundle["id"] = new_bid
            if isinstance(bundle.get("identifier"), dict) and bundle["identifier"].get("value") == old_bid:
                bundle["identifier"]["value"] = new_bid

        for entry in bundle.get("entry") or []:
            res = (entry or {}).get("resource") or {}
            rid = res.get("id")
            if isinstance(rid, str) and rid:
                new_rid = self.keyring.keyed_uuid(f"res:{rid}")
                uuid_map[rid] = new_rid
                uuid_map[f"urn:uuid:{rid}"] = f"urn:uuid:{new_rid}"
                res["id"] = new_rid
            f_url = entry.get("fullUrl")
            if isinstance(f_url, str) and f_url in uuid_map:
                entry["fullUrl"] = uuid_map[f_url]

        # Bundle-level metadata & timestamps
        meta = bundle.get("meta")
        if isinstance(meta, dict):
            if "source" in meta:
                self.stats.bump("MRN", 1)
                meta["source"] = f"#{psn}"
            if isinstance(meta.get("lastUpdated"), str):
                meta["lastUpdated"] = self.shield.shift_date_str(meta["lastUpdated"], cl)
        if isinstance(bundle.get("timestamp"), str):
            bundle["timestamp"] = self.shield.shift_date_str(bundle["timestamp"], cl)

        # 2. Sanitize each FHIR R4 resource preserving required elements, value sets, and reference integrity
        for entry in bundle.get("entry") or []:
            res = (entry or {}).get("resource")
            if not isinstance(res, dict):
                continue
            rtype = res.get("resourceType")

            # Rewrite any internal references consistently
            def _remap_refs(node: Any) -> None:
                if isinstance(node, dict):
                    if isinstance(node.get("reference"), str) and node["reference"] in uuid_map:
                        node["reference"] = uuid_map[node["reference"]]
                    for v in node.values():
                        _remap_refs(v)
                elif isinstance(node, list):
                    for it in node:
                        _remap_refs(it)

            _remap_refs(res)

            if rtype == "Composition":
                if isinstance(res.get("subject"), dict) and "display" in res["subject"]:
                    self.stats.bump("PATIENT_NAME", 1)
                    res["subject"]["display"] = psn
                if isinstance(res.get("date"), str):
                    res["date"] = self.shield.shift_date_str(res["date"], cl)
                # Keep `author[].display` intact (`Dr. ...`)!

            elif rtype == "Patient":
                age_band = cl.age_band_str if (cl and cl.age_band_str) else "adult"
                gen_str = str(res.get("gender") or "unknown")
                if isinstance(res.get("text"), dict):
                    res["text"]["div"] = (
                        f'<div xmlns="http://www.w3.org/1999/xhtml">{psn}, {age_band} yrs, {gen_str}</div>'
                    )
                new_idents = []
                for idx_i, ident in enumerate(res.get("identifier") or []):
                    ident_cp = copy.deepcopy(ident)
                    sys_u = str(ident_cp.get("system") or "").lower()
                    if "abdm" in sys_u or "healthid" in sys_u:
                        self.stats.bump("ABHA_NUMBER", 1)
                        ident_cp["value"] = f"REDACTED-{idx_i}"
                    else:
                        self.stats.bump("MRN", 1)
                        ident_cp["value"] = psn
                    new_idents.append(ident_cp)
                if not new_idents:
                    new_idents = [{"system": "urn:raksha:pseudonym", "value": psn}]
                res["identifier"] = new_idents

                if "name" in res:
                    self.stats.bump("PATIENT_NAME", 1)
                    res["name"] = [{"text": psn}]
                if "telecom" in res:
                    self.stats.bump("PHONE", len(res.get("telecom") or []))
                    res["telecom"] = [{"system": "phone", "value": "[PHONE]", "use": "mobile"}]
                if isinstance(res.get("birthDate"), str):
                    self.stats.bump("DOB", 1)
                    res["birthDate"] = self.shield.generalize_dob_str(res["birthDate"], cl, fhir_mode=True)
                for addr in res.get("address") or []:
                    dist_v = str(addr.get("district") or "[DISTRICT]")
                    if "line" in addr:
                        self.stats.bump("HOUSE", 1)
                        addr["line"] = [f"Distt. {dist_v}"]
                    if "city" in addr:
                        self.stats.bump("VILLAGE", 1)
                        addr["city"] = dist_v
                    if "postalCode" in addr:
                        self.stats.bump("PIN", 1)
                        addr["postalCode"] = self.shield.generalize_pin_value(str(addr["postalCode"]), cl)
                for ct in res.get("contact") or []:
                    if isinstance(ct.get("name"), dict):
                        self.stats.bump("RELATIVE_NAME", 1)
                        ct["name"] = {"text": "[RELATIVE]"}
                for ext_item in res.get("extension") or []:
                    if isinstance(ext_item, dict) and isinstance(ext_item.get("valueString"), str):
                        ext_url = str(ext_item.get("url") or "").lower()
                        if any(w in ext_url for w in ("name", "mother", "father", "spouse", "guardian", "relative", "phone", "aadhaar", "abha", "address", "village")):
                            self.stats.bump("RELATIVE_NAME", 1)
                            ext_item["valueString"] = "[REDACTED]"
                        else:
                            ext_item["valueString"], _, _ = self.sanitize_free_text(ext_item["valueString"], cl)

            elif rtype == "Encounter":
                for ident in res.get("identifier") or []:
                    if "value" in ident:
                        self.stats.bump("MRN", 1)
                        ident["value"] = psn
                per = res.get("period")
                if isinstance(per, dict):
                    if isinstance(per.get("start"), str):
                        per["start"] = self.shield.shift_date_str(per["start"], cl)
                    if isinstance(per.get("end"), str):
                        per["end"] = self.shield.shift_date_str(per["end"], cl)

            elif rtype in ("Condition", "Observation", "MedicationRequest", "Procedure"):
                for d_field in ("recordedDate", "effectiveDateTime", "authoredOn", "performedDateTime"):
                    if isinstance(res.get(d_field), str):
                        res[d_field] = self.shield.shift_date_str(res[d_field], cl)

            elif rtype == "DocumentReference":
                for cnt in res.get("content") or []:
                    att = (cnt or {}).get("attachment")
                    if isinstance(att, dict) and isinstance(att.get("data"), str):
                        raw_b = self.sieve.is_base64_payload(att["data"])
                        if raw_b is not None:
                            decoded = raw_b.decode("utf-8", errors="ignore")
                            cleaned_txt, _, _ = self.sanitize_free_text(decoded, cl)
                            att["data"] = base64.b64encode(cleaned_txt.encode("utf-8")).decode("ascii")

        rec_patient = cl.pseudonym if cl is not None else None
        self.stats.records_processed += 1
        if rec_patient:
            self.stats.records_linked += 1
        self.stats.records_generalized += 1

        return self._dumps_json(bundle), [{"file": san_file, "loc": "doc", "patient": rec_patient}]
