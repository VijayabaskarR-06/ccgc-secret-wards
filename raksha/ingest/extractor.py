"""Structured record signature extraction for CSV/TSV, JSON, FHIR R4, and Text documents."""
from __future__ import annotations

import base64
import datetime as dt
import re
from typing import Any

from raksha.detect.phonetics import fold_indic_digits, normalize_place_token
from raksha.detect.sieve import (
    ColumnSemantic,
    DATE_TOKEN_RE,
    MRN_RE,
    PHONE_RE,
    PIISieve,
    RecordExtraction,
    classify_column_name,
    infer_prefer_mdy,
    normalize_gender,
    parse_flexible_date,
)
from raksha.ingest.reader import IngestedDocument


class DocumentRecordExtractor:
    """Extracts `RecordExtraction` signatures across all supported formats in Pass 1."""

    def __init__(self, sieve: PIISieve) -> None:
        self.sieve = sieve

    def extract_all(self, doc: IngestedDocument) -> list[RecordExtraction]:
        if doc.status != "ok":
            return []
        if doc.doc_format in ("csv", "tsv"):
            return self._extract_csv(doc)
        if doc.doc_format == "fhir":
            return [self._extract_fhir(doc)]
        if doc.doc_format == "json_records":
            return self._extract_json_records(doc)
        if doc.doc_format == "json_doc":
            return [self._extract_json_doc(doc)]
        if doc.doc_format == "jsonl":
            return [
                self._extract_json_obj(doc.rel_path, f"row:{i}", obj)
                for i, obj in enumerate(doc.json_data or [])
                if isinstance(obj, dict)
            ]
        return [self.sieve.extract_text_record_signature(doc.rel_path, "doc", doc.raw_text)]

    def _extract_csv(self, doc: IngestedDocument) -> list[RecordExtraction]:
        header = doc.csv_header
        rows = doc.csv_rows
        if not header:
            return []
        prefer_mdy = infer_prefer_mdy(doc.raw_text, doc.rel_path)
        col_sems = [
            classify_column_name(h, [r[j] for r in rows[:30] if j < len(r)])
            for j, h in enumerate(header)
        ]

        extractions: list[RecordExtraction] = []
        for r_idx, row in enumerate(rows):
            rec = RecordExtraction(doc_rel=doc.rel_path, loc=f"row:{r_idx}")
            first_name = ""
            last_name = ""
            adm_d = dis_d = None

            for j, cell in enumerate(row):
                val = cell.strip()
                if not val:
                    continue
                sem = col_sems[j]
                h_low = header[j].lower()

                if sem == ColumnSemantic.MRN:
                    rec.strong_ids["MRN"].add(self.sieve.canonical_mrn(val))
                elif sem == ColumnSemantic.PATIENT_NAME:
                    rec.patient_names.append(val)
                elif sem == ColumnSemantic.FIRST_NAME:
                    first_name = val
                elif sem == ColumnSemantic.LAST_NAME:
                    last_name = val
                elif sem == ColumnSemantic.RELATIVE_NAME:
                    # Strip leading S/o, W/o, D/o if embedded in guardian column
                    cleaned_rel = re.sub(r"^(?i:[sdwfcg]/o)\s+", "", val).strip()
                    if cleaned_rel:
                        rec.relative_names.append(cleaned_rel)
                    if not rec.gender:
                        if re.match(r"^w/o\b", val, re.I):
                            rec.gender = "F"
                        elif re.match(r"^s/o\b", val, re.I):
                            rec.gender = "M"
                        elif re.match(r"^d/o\b", val, re.I):
                            rec.gender = "F"
                elif sem == ColumnSemantic.RELATION_TYPE and not rec.gender:
                    if val.lower().startswith("w/o"):
                        rec.gender = "F"
                    elif val.lower().startswith("s/o"):
                        rec.gender = "M"
                    elif val.lower().startswith("d/o"):
                        rec.gender = "F"
                elif sem == ColumnSemantic.GENDER:
                    g = normalize_gender(val)
                    if g:
                        rec.gender = g
                elif sem == ColumnSemantic.AGE:
                    m_num = re.search(r"-?\d{1,3}", fold_indic_digits(val))
                    if m_num:
                        age_v = int(m_num.group(0))
                        if 0 <= age_v <= 120:
                            rec.age = age_v
                elif sem == ColumnSemantic.AGE_SEX:
                    folded_v = fold_indic_digits(val)
                    m_num = re.search(r"\d{1,3}", folded_v)
                    if m_num:
                        rec.age = int(m_num.group(0))
                    g = normalize_gender(folded_v)
                    if g:
                        rec.gender = g
                elif sem == ColumnSemantic.DOB:
                    d_obj, _ = parse_flexible_date(val, prefer_mdy=prefer_mdy or "mm/dd" in h_low)
                    if d_obj:
                        rec.dob_iso = d_obj.isoformat()
                elif sem == ColumnSemantic.PHONE:
                    ph = self.sieve.canonical_phone(val)
                    if ph:
                        rec.strong_ids["PHONE"].add(ph)
                elif sem == ColumnSemantic.EMAIL:
                    rec.strong_ids["EMAIL"].add(val.lower())
                elif sem == ColumnSemantic.AADHAAR:
                    aa = self.sieve.canonical_aadhaar(val)
                    if aa:
                        rec.strong_ids["AADHAAR"].add(aa)
                        rec.aadhaar_last4.add(aa[-4:])
                    else:
                        d4 = re.sub(r"\D", "", fold_indic_digits(val))[-4:]
                        if len(d4) == 4:
                            rec.aadhaar_last4.add(d4)
                elif sem == ColumnSemantic.ABHA:
                    digits = re.sub(r"\D", "", fold_indic_digits(val))
                    if len(digits) == 14:
                        rec.strong_ids["ABHA"].add(digits)
                    elif "@" in val:
                        rec.strong_ids["ABHA"].add(val.lower())
                elif sem == ColumnSemantic.PAN:
                    rec.strong_ids["PAN"].add(val.upper())
                elif sem == ColumnSemantic.INSURANCE_ID:
                    rec.strong_ids["INSURANCE"].add(val.upper())
                elif sem == ColumnSemantic.VILLAGE:
                    rec.village_norm = normalize_place_token(val)
                elif sem == ColumnSemantic.TEHSIL:
                    rec.tehsil_norm = normalize_place_token(val)
                elif sem == ColumnSemantic.DISTRICT:
                    rec.district_norm = normalize_place_token(val)
                elif sem == ColumnSemantic.PIN:
                    digits = re.sub(r"\D", "", fold_indic_digits(val))
                    if len(digits) == 6:
                        rec.pin = digits
                elif sem == ColumnSemantic.CLINICAL_DATE:
                    d_obj, _ = parse_flexible_date(val, prefer_mdy=prefer_mdy or "mm/dd" in h_low)
                    if d_obj:
                        rec.clinical_dates.append(d_obj)
                        if "admission" in h_low:
                            adm_d = d_obj
                        elif "discharge" in h_low:
                            dis_d = d_obj
                elif sem == ColumnSemantic.CLINICAL_KEEP:
                    if "procedure" in h_low or "package" in h_low:
                        rec.diagnoses.add(val)
                elif sem in (ColumnSemantic.FREE_TEXT, ColumnSemantic.ADDRESS_LINE):
                    # Also scan free-text remarks/notes cells for inline PII
                    ents, _, _ = self.sieve.detect_free_text_entities(
                        val, is_address_field=(sem == ColumnSemantic.ADDRESS_LINE)
                    )
                    for ent in ents:
                        if ent.etype == "PHONE":
                            ph = self.sieve.canonical_phone(ent.surface)
                            if ph:
                                rec.strong_ids["PHONE"].add(ph)
                        elif ent.etype == "MRN":
                            rec.strong_ids["MRN"].add(self.sieve.canonical_mrn(ent.surface))
                        elif ent.etype == "PATIENT_NAME":
                            rec.patient_names.append(ent.surface)
                        elif ent.etype == "RELATIVE_NAME":
                            rec.relative_names.append(ent.surface)

            if first_name or last_name:
                combined = f"{first_name} {last_name}".strip()
                if combined:
                    rec.patient_names.insert(0, combined)
            # Infer age from DOB when age column is missing or corrupted (e.g. -2 वर्ष)
            if rec.age is None and rec.dob_iso:
                by = int(rec.dob_iso[:4])
                ref_y = rec.clinical_dates[0].year if rec.clinical_dates else 2026
                if 0 <= ref_y - by <= 120:
                    rec.age = ref_y - by
            if adm_d and dis_d and dis_d >= adm_d:
                rec.stay_days = (dis_d - adm_d).days

            rec.is_patient_bearing = bool(
                any(rec.strong_ids.values()) or rec.patient_names or rec.relative_names
            )
            extractions.append(rec)
        return extractions

    def _extract_json_records(self, doc: IngestedDocument) -> list[RecordExtraction]:
        key = doc.json_record_key
        if not key or not isinstance(doc.json_data, dict):
            return [self._extract_json_doc(doc)]
        items = doc.json_data.get(key) or []
        pointer_key = key.replace("~", "~0").replace("/", "~1")
        out: list[RecordExtraction] = []
        for idx, item in enumerate(items):
            if isinstance(item, dict):
                out.append(self._extract_json_obj(doc.rel_path, f"/{pointer_key}/{idx}", item))
        return out

    def _extract_json_doc(self, doc: IngestedDocument) -> RecordExtraction:
        if isinstance(doc.json_data, dict):
            rec = self._extract_json_obj(doc.rel_path, "doc", doc.json_data)
        else:
            rec = RecordExtraction(doc_rel=doc.rel_path, loc="doc")
        # Check filename for phone/MRN clues (e.g. lab/7148988804_report_0047.json)
        fname = doc.rel_path.rsplit("/", 1)[-1]
        for m in MRN_RE.finditer(fname):
            rec.strong_ids["MRN"].add(self.sieve.canonical_mrn(m.group(0)))
        for m in PHONE_RE.finditer(fname):
            ph = self.sieve.canonical_phone(m.group(0))
            if ph:
                rec.strong_ids["PHONE"].add(ph)
        rec.is_patient_bearing = bool(
            any(rec.strong_ids.values()) or rec.patient_names or rec.relative_names
        )
        return rec

    def _extract_json_obj(self, rel_path: str, loc: str, obj: dict[str, Any]) -> RecordExtraction:
        rec = RecordExtraction(doc_rel=rel_path, loc=loc)
        prefer_mdy = "arogya" in rel_path.lower()

        def _walk(node: Any, path_keys: tuple[str, ...]) -> None:
            if isinstance(node, dict):
                # Special check for split first/last name dict: {"first": "Sunita", "last": "Patel", "local": "सुनीता पटेल"}
                if ("first" in node or "last" in node) and any(k in path_keys for k in ("name", "patient", "guardian")):
                    fn = str(node.get("first") or "").strip()
                    ln = str(node.get("last") or "").strip()
                    full = f"{fn} {ln}".strip()
                    target_list = rec.relative_names if "guardian" in path_keys else rec.patient_names
                    if full:
                        target_list.append(full)
                    loc_n = str(node.get("local") or "").strip()
                    if loc_n:
                        target_list.append(loc_n)
                    return

                for k, v in node.items():
                    _walk(v, path_keys + (k,))
            elif isinstance(node, list):
                for item in node:
                    _walk(item, path_keys)
            elif node is not None:
                last_k = path_keys[-1] if path_keys else ""
                parent_k = path_keys[-2].lower() if len(path_keys) >= 2 else ""
                sval = str(node).strip()
                if not sval:
                    return

                # Base64 attachment check
                if isinstance(node, str):
                    raw_b64 = self.sieve.is_base64_payload(sval)
                    if raw_b64 is not None:
                        sub_rec = self.sieve.extract_text_record_signature(
                            rel_path, loc, raw_b64.decode("utf-8", errors="ignore")
                        )
                        for id_k, id_v in sub_rec.strong_ids.items():
                            rec.strong_ids[id_k].update(id_v)
                        rec.patient_names.extend(sub_rec.patient_names)
                        rec.relative_names.extend(sub_rec.relative_names)
                        return

                # Disambiguate nested `name` key: panel.name / facility.name / test.name vs patient/guardian/raised_by.name
                if last_k.lower() == "name":
                    if parent_k in ("facility", "panels", "organization", "department", "hospital", "lab"):
                        return
                    if parent_k in ("guardian", "relative", "attendant", "contact"):
                        rec.relative_names.append(sval)
                        return
                    if parent_k in ("patient", "raised_by", "caller", "") or len(path_keys) == 1:
                        rec.patient_names.append(sval)
                        return

                sem = classify_column_name(last_k)
                if sem == ColumnSemantic.MRN:
                    rec.strong_ids["MRN"].add(self.sieve.canonical_mrn(sval))
                elif sem == ColumnSemantic.PATIENT_NAME:
                    rec.patient_names.append(sval)
                elif sem == ColumnSemantic.RELATIVE_NAME:
                    rec.relative_names.append(re.sub(r"^(?i:[sdwfcg]/o)\s+", "", sval).strip())
                elif sem == ColumnSemantic.RELATION_TYPE and not rec.gender:
                    if sval.lower().startswith("w/o"):
                        rec.gender = "F"
                    elif sval.lower().startswith("s/o"):
                        rec.gender = "M"
                    elif sval.lower().startswith("d/o"):
                        rec.gender = "F"
                elif sem == ColumnSemantic.GENDER:
                    g = normalize_gender(sval)
                    if g:
                        rec.gender = g
                elif sem == ColumnSemantic.AGE and isinstance(node, (int, float, str)):
                    m_n = re.search(r"-?\d{1,3}", fold_indic_digits(sval))
                    if m_n and 0 <= int(m_n.group(0)) <= 120:
                        rec.age = int(m_n.group(0))
                elif sem == ColumnSemantic.AGE_SEX:
                    m_n = re.search(r"\d{1,3}", fold_indic_digits(sval))
                    if m_n:
                        rec.age = int(m_n.group(0))
                    g = normalize_gender(sval)
                    if g:
                        rec.gender = g
                elif sem == ColumnSemantic.DOB:
                    d_obj, _ = parse_flexible_date(sval, prefer_mdy=prefer_mdy)
                    if d_obj:
                        rec.dob_iso = d_obj.isoformat()
                elif sem == ColumnSemantic.PHONE:
                    ph = self.sieve.canonical_phone(sval)
                    if ph:
                        rec.strong_ids["PHONE"].add(ph)
                elif sem == ColumnSemantic.EMAIL:
                    rec.strong_ids["EMAIL"].add(sval.lower())
                elif sem == ColumnSemantic.AADHAAR:
                    aa = self.sieve.canonical_aadhaar(sval)
                    if aa:
                        rec.strong_ids["AADHAAR"].add(aa)
                        rec.aadhaar_last4.add(aa[-4:])
                elif sem == ColumnSemantic.ABHA:
                    digits = re.sub(r"\D", "", fold_indic_digits(sval))
                    if len(digits) == 14:
                        rec.strong_ids["ABHA"].add(digits)
                    elif "@" in sval:
                        rec.strong_ids["ABHA"].add(sval.lower())
                elif sem == ColumnSemantic.PAN:
                    rec.strong_ids["PAN"].add(sval.upper())
                elif sem == ColumnSemantic.INSURANCE_ID:
                    rec.strong_ids["INSURANCE"].add(sval.upper())
                elif sem == ColumnSemantic.VILLAGE:
                    rec.village_norm = normalize_place_token(sval)
                elif sem == ColumnSemantic.TEHSIL:
                    rec.tehsil_norm = normalize_place_token(sval)
                elif sem == ColumnSemantic.DISTRICT:
                    rec.district_norm = normalize_place_token(sval)
                elif sem == ColumnSemantic.PIN:
                    digits = re.sub(r"\D", "", fold_indic_digits(sval))
                    if len(digits) == 6:
                        rec.pin = digits
                elif sem == ColumnSemantic.CLINICAL_DATE and isinstance(node, str):
                    d_obj, _ = parse_flexible_date(sval.split("T")[0], prefer_mdy=prefer_mdy)
                    if d_obj:
                        rec.clinical_dates.append(d_obj)
                elif last_k == "code" and parent_k == "diagnosis":
                    rec.diagnoses.add(sval)
                elif isinstance(node, str) and last_k in ("notes", "remarks", "line", "address", "history", "complaints"):
                    ents, _, _ = self.sieve.detect_free_text_entities(
                        sval, is_address_field=(last_k in ("line", "address"))
                    )
                    for ent in ents:
                        if ent.etype == "PATIENT_NAME":
                            rec.patient_names.append(ent.surface)
                        elif ent.etype == "RELATIVE_NAME":
                            rec.relative_names.append(ent.surface)
                        elif ent.etype == "PHONE":
                            ph = self.sieve.canonical_phone(ent.surface)
                            if ph:
                                rec.strong_ids["PHONE"].add(ph)
                        elif ent.etype == "MRN":
                            rec.strong_ids["MRN"].add(self.sieve.canonical_mrn(ent.surface))

        _walk(obj, ())
        if rec.age is None and rec.dob_iso:
            by = int(rec.dob_iso[:4])
            ref_y = rec.clinical_dates[0].year if rec.clinical_dates else 2026
            if 0 <= ref_y - by <= 120:
                rec.age = ref_y - by
        rec.is_patient_bearing = bool(
            any(rec.strong_ids.values()) or rec.patient_names or rec.relative_names
        )
        return rec

    def _extract_fhir(self, doc: IngestedDocument) -> RecordExtraction:
        rec = RecordExtraction(doc_rel=doc.rel_path, loc="doc")
        bundle = doc.json_data if isinstance(doc.json_data, dict) else {}
        meta_src = str((bundle.get("meta") or {}).get("source") or "").strip()
        if meta_src.startswith("#") and len(meta_src) > 2:
            rec.strong_ids["MRN"].add(self.sieve.canonical_mrn(meta_src[1:]))

        adm_d = dis_d = None
        for entry in bundle.get("entry") or []:
            res = (entry or {}).get("resource") or {}
            rtype = res.get("resourceType")
            if rtype == "Patient":
                for ident in res.get("identifier") or []:
                    sys_u = str(ident.get("system") or "").lower()
                    val = str(ident.get("value") or "").strip()
                    if not val:
                        continue
                    if "abdm" in sys_u or "healthid" in sys_u or re.match(r"^\d{2}-\d{4}-\d{4}-\d{4}$", val):
                        rec.strong_ids["ABHA"].add(re.sub(r"\D", "", val))
                    elif "aadhaar" in sys_u or (len(re.sub(r"\D", "", val)) == 12):
                        rec.strong_ids["AADHAAR"].add(re.sub(r"\D", "", val))
                    else:
                        rec.strong_ids["MRN"].add(self.sieve.canonical_mrn(val))
                for nm in res.get("name") or []:
                    if nm.get("text"):
                        rec.patient_names.append(str(nm["text"]))
                    else:
                        gv = " ".join(nm.get("given") or [])
                        fm = str(nm.get("family") or "")
                        full = f"{gv} {fm}".strip()
                        if full:
                            rec.patient_names.append(full)
                for tel in res.get("telecom") or []:
                    val = str(tel.get("value") or "").strip()
                    if tel.get("system") == "email" or "@" in val:
                        rec.strong_ids["EMAIL"].add(val.lower())
                    else:
                        ph = self.sieve.canonical_phone(val)
                        if ph:
                            rec.strong_ids["PHONE"].add(ph)
                g = normalize_gender(str(res.get("gender") or ""))
                if g:
                    rec.gender = g
                bd = str(res.get("birthDate") or "").strip()
                if bd:
                    d_obj, _ = parse_flexible_date(bd)
                    if d_obj:
                        rec.dob_iso = d_obj.isoformat()
                for addr in res.get("address") or []:
                    if addr.get("city"):
                        rec.village_norm = normalize_place_token(str(addr["city"]))
                    if addr.get("district"):
                        rec.district_norm = normalize_place_token(str(addr["district"]))
                    if addr.get("postalCode"):
                        rec.pin = re.sub(r"\D", "", str(addr["postalCode"]))
                for ct in res.get("contact") or []:
                    cn = (ct.get("name") or {}).get("text")
                    if cn:
                        rec.relative_names.append(str(cn))
            elif rtype == "Encounter":
                for ident in res.get("identifier") or []:
                    val = str(ident.get("value") or "").strip()
                    if val:
                        rec.strong_ids["MRN"].add(self.sieve.canonical_mrn(val))
                per = res.get("period") or {}
                if per.get("start"):
                    d_s, _ = parse_flexible_date(str(per["start"]).split("T")[0])
                    if d_s:
                        adm_d = d_s
                        rec.clinical_dates.append(d_s)
                if per.get("end"):
                    d_e, _ = parse_flexible_date(str(per["end"]).split("T")[0])
                    if d_e:
                        dis_d = d_e
                        rec.clinical_dates.append(d_e)
            elif rtype == "Condition":
                for cod in ((res.get("code") or {}).get("coding") or []):
                    if cod.get("code"):
                        rec.diagnoses.add(str(cod["code"]))
                if res.get("recordedDate"):
                    d_c, _ = parse_flexible_date(str(res["recordedDate"]).split("T")[0])
                    if d_c:
                        rec.clinical_dates.append(d_c)
            elif rtype == "Procedure":
                txt = str((res.get("code") or {}).get("text") or "")
                if txt:
                    rec.diagnoses.add(txt)
            elif rtype == "DocumentReference":
                for cnt in res.get("content") or []:
                    b64_d = str((cnt.get("attachment") or {}).get("data") or "")
                    raw_b = self.sieve.is_base64_payload(b64_d)
                    if raw_b is not None:
                        sub = self.sieve.extract_text_record_signature(
                            doc.rel_path, "doc", raw_b.decode("utf-8", errors="ignore")
                        )
                        for ik, iv in sub.strong_ids.items():
                            rec.strong_ids[ik].update(iv)

        if adm_d and dis_d and dis_d >= adm_d:
            rec.stay_days = (dis_d - adm_d).days
        if rec.age is None and rec.dob_iso:
            ref_y = rec.clinical_dates[0].year if rec.clinical_dates else 2026
            rec.age = max(0, ref_y - int(rec.dob_iso[:4]))
        rec.is_patient_bearing = True
        return rec
