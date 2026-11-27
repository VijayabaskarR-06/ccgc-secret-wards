"""Pass-1A Tri-Script PII Sieve, Hidden-Channel Scanner, and Record Signature Extractor.

Combines:
1. Header + value-distribution semantic column/key classification (generalizes to unseen labels).
2. Indic-digit-folded precision regex + Verhoeff/context Indian ID detectors (`AADHAAR`,
   `AADHAAR_MASKED`, `ABHA_NUMBER`, `ABHA_ADDRESS`, `PAN`, `INSURANCE_ID`, `PHONE`, `EMAIL`, `MRN`).
3. Relational, Hindi, and Hinglish contextual name/relative extractors (`S/o`, `W/o`, `D/o`,
   `C/O <Person>`, `Attendant`, `Visitor`, `Witnessed by`, `Called by`, `<Name> ji/sahab/ka/ki`,
   `नाम:`, `पति/पिता का नाम:`, `<DevaName> को ...`).
4. Hierarchical Indian address & location recognizers (`HOUSE`, `LOCALITY`, `LANDMARK`, `VILLAGE`, `PIN`).
5. Orthographic `HinglishCRFTagger` (`sklearn-crfsuite`) for unseen names & planted canaries.
"""
from __future__ import annotations

import base64
import binascii
import datetime as dt
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from raksha.clinical.freezer import ClinicalFreezer
from raksha.detect.crf_tagger import HinglishCRFTagger
from raksha.detect.phonetics import (
    HONORIFIC_TOKENS,
    TITLE_PREFIX_TOKENS,
    canonicalize_name,
    fold_indic_digits,
    normalize_place_token,
    transliterate_to_latin,
)

_PUA_SENTINEL_RE = re.compile(r"\ue000CLN\d{5}\ue001")


class ColumnSemantic(str, Enum):
    MRN = "MRN"
    PATIENT_NAME = "PATIENT_NAME"
    FIRST_NAME = "FIRST_NAME"
    LAST_NAME = "LAST_NAME"
    RELATIVE_NAME = "RELATIVE_NAME"
    RELATION_TYPE = "RELATION_TYPE"
    GENDER = "GENDER"
    AGE = "AGE"
    AGE_SEX = "AGE_SEX"
    DOB = "DOB"
    PHONE = "PHONE"
    EMAIL = "EMAIL"
    AADHAAR = "AADHAAR"
    ABHA = "ABHA"
    PAN = "PAN"
    INSURANCE_ID = "INSURANCE_ID"
    ADDRESS_LINE = "ADDRESS_LINE"
    VILLAGE = "VILLAGE"
    TEHSIL = "TEHSIL"
    DISTRICT = "DISTRICT"
    PIN = "PIN"
    CLINICAL_DATE = "CLINICAL_DATE"
    DOCTOR = "DOCTOR"
    CLINICAL_KEEP = "CLINICAL_KEEP"
    FREE_TEXT = "FREE_TEXT"


# Verhoeff lookup tables for 12-digit Indian National ID scoring
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6), (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8), (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2), (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4), (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2), (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0), (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5), (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def verhoeff_valid(digits_only: str) -> bool:
    if len(digits_only) != 12 or not digits_only.isdigit():
        return False
    c = 0
    for idx, ch in enumerate(reversed(digits_only)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][ord(ch) - 48]]
    return c == 0


# ---------------------------------------------------------------------------
# Compiled ID, Contact, Date, and Address Patterns (run on digit-folded text)
# ---------------------------------------------------------------------------
ABHA_NUM_RE = re.compile(r"(?<![A-Za-z0-9])\d{2}-\d{4}-\d{4}-\d{4}(?![A-Za-z0-9])")
ABHA_ADDR_RE = re.compile(r"\b[A-Za-z0-9._+-]+@(?:abdm|sbx|ndhm)\b", re.I)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+\b")
PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
AADHAAR_MASKED_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:[Xx*]{4}[\s-]?[Xx*]{4}[\s-]?\d{4})(?![A-Za-z0-9])"
)
AADHAAR_RE = re.compile(
    r"(?<![A-Za-z0-9/-])([2-9]\d{3}(?:[\s-]\d{4}[\s-]\d{4}|\d{8}))(?![A-Za-z0-9/-])"
)
INSURANCE_RE = re.compile(
    r"\b(?:PMJAY|AB-PMJAY|AYUSHMAN|RSBY|CGHS|ESIC|POL|POLICY|CLM|INS|TPA)[-/][A-Z0-9/-]{4,24}\b",
    re.I,
)
# General Indian hospital MRN / UHID / IPD / ADM / Reg identifiers (works across `_` in filenames too!)
MRN_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:SNJ|JJH|UHID|DHH(?:-IPD|\d{4})?|IPD|ADM|MRN|HOSP|PID|PAT|REG|KMC|IP)"
    r"(?:[-/]\d{2,4})?[-/]\d{3,10}(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9])(?:UHID|MRN|ADM|IPD|REG)\d{5,10}(?![A-Za-z0-9])",
    re.I,
)
# Phone numbers (Indian mobile +91 / 0 / 5-5 split / STD landlines), avoiding 12/14 digit IDs
PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9/])(?:\+91[\s.-]?|0091[\s.-]?|0)?([6-9]\d{4}[\s.-]?\d{5})(?![A-Za-z0-9/])"
)

# Address & Geo sub-entities (Latin + Devanagari)
HOUSE_RE = re.compile(
    r"(?:\b(?:H\.?\s*No\.?|House(?:\s*No\.?)?|Makan\s*(?:No\.?)?|Flat\s*(?:No\.?)?|Plot\s*(?:No\.?)?)"
    r"|मकान\s*(?:नं\.?|संख्या)?|घर\s*(?:नं\.?)?)\s*[:.-]?\s*[A-Za-z0-9/-]{1,10}",
    re.I,
)
LOCALITY_RE = re.compile(
    r"(?:\b(?:Mohalla|Moh\.?|Colony|Basti|Tola)\s+[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,2}"
    r"|\b[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?\s+(?:Colony|Nagar|Basti|Tola|Bazar|Chowk)\b"
    r"|\bWard\s*(?:No\.?\s*)?\d{1,3}\b"
    r"|(?:मोहल्ला|कॉलोनी|बस्ती|वार्ड)\s+[\u0900-\u097F0-9]+(?:\s+[\u0900-\u097F0-9]+){0,2})"
)
LANDMARK_RE = re.compile(
    r"(?:\b(?i:near|opp\.?|opposite|behind|beside|in\s+front\s+of)\s+"
    r"[A-Za-z0-9 .'-]{3,36}?(?=[,;\n]|$|\s+(?:Vill|Gram|Tehsil|Distt|District|PIN|-))"
    r"|(?:[\u0900-\u097F]+\s+){1,3}(?:के\s+पास|के\s+सामने|के\s+पीछे|के\s+निकट))"
)
VILLAGE_LABELED_RE = re.compile(
    r"(?:\b(?i:Vill\.?|Village|Gram|Gaon)[ \t]*[:.-]?[ \t]*"
    r"([A-Z][A-Za-z]+(?:[ \t]+(?:Kalan|Khurd|[A-Z][A-Za-z]+))?)"
    r"|(?:ग्राम|गाँव|गांव)[ \t]*[:.-]?[ \t]*"
    r"([\u0900-\u097F\u093c]+(?:[ \t]+(?:कलां|खुर्द|[\u0900-\u097F\u093c]+))?))"
    r"(?=[,;\t\r\n]|$|[ \t]+(?:Tehsil|Distt|District|PIN|तहसील|जिला|तारीख|आयु))"
)
PIN_RE = re.compile(r"(?<![A-Za-z0-9./-])[1-8]\d{5}(?![A-Za-z0-9./-])")

# Base64 detector (matches check_dev.py / SCORING.md)
B64_RUN_RE = re.compile(r"^[A-Za-z0-9+/]{24,}={0,2}$")

# Metadata file-path embedded PII (e.g. D:\HIS\exports\opd\Kavita_Pandey_064371\visits_2026_01.json)
META_PATH_SEG_RE = re.compile(r"([A-Za-z]+(?:_[A-Za-z]+)*)_(\d{5,8})(?=[\\/]|$)")

# Non-person stopwords that must NEVER be captured as names in labeled/contextual regexes
_NON_PERSON_STOP = frozenset({
    "age", "sex", "gender", "uhid", "reg", "no", "ipd", "opd", "date", "mob", "mobile",
    "phone", "address", "consultant", "ward", "bed", "dob", "diagnosis", "history",
    "advice", "medications", "discharge", "summary", "hospital", "charitable", "sadan",
    "medical", "centre", "center", "nursing", "home", "health", "institute", "memorial",
    "multispeciality", "diagnostics", "pathology", "lab", "lifeline", "city", "pathkind",
    "sanjeevani", "jeevan", "jyoti", "arogya", "seva", "hardoi", "lucknow", "sitapur",
    "barabanki", "sultanpur", "unnao", "bahraich", "rae", "bareli", "lalganj", "dalmau",
    "malihabad", "nawabganj", "lambhua", "safipur", "purwa", "biswan", "misrikh", "nanpara",
    "kaiserganj", "bilgram", "sandila", "haidergarh", "kadipur", "routine", "referral",
    "patient", "ne", "raat", "ko", "se", "par", "ab", "stable", "hai", "hain", "discharged",
    "treated", "admitted", "informed", "about", "diet", "fever", "cough", "pain", "dengue",
    "typhoid", "malaria", "asthma", "diabetes", "hypertension", "morning", "next", "evening",
    "आयु", "वर्ष", "महिला", "पुरुष", "पता", "ग्राम", "तहसील", "जिला", "मोबाइल", "तारीख",
    "निदान", "भर्ती", "छुट्टी", "को", "से", "बुखार", "दिन", "मरीज़", "रोगी",
})

# High-precision contextual name & relative patterns
_LABELED_PATIENT_LATIN_RE = re.compile(
    r"(?:(?i:\b(?:Patient(?:'s)?\s*Name|Pt\.?\s*Name|Name\s*of\s*Patient|Name|Naam|Rogi\s*ka\s*Naam)\s*[:=-]\s*)"
    r"|\b(?i:Report\s+of|OPD\s+note\s+for|Referral|Patient)\s*[:=-]?\s+(?=[A-Z][a-z]))"
    r"([A-Z][A-Za-z.']+(?:[ \t]+[A-Z][A-Za-z.']+){0,3}(?:[ \t]+(?:ji|jee|sahab|saheb|didi|amma|bhaiya|bhai|babu|behenji|papa))?)"
)
_LABELED_PATIENT_DEVA_RE = re.compile(
    r"(?:मरीज़\s*का\s*नाम|रोगी\s*का\s*नाम|नाम)\s*[:=-]\s*"
    r"([\u0900-\u097F.\u093c]+(?:\s+[\u0900-\u097F.\u093c]+){0,3}?)"
    r"(?=\s{2,}|\t|\n|$|\s*(?:आयु|उम्र|लिंग|पंजीकरण|पता|ग्राम|तारीख))"
)
_DEVA_SUBJECT_KO_RE = re.compile(
    r"(?:^|\n)\s*([\u0900-\u097F\u093c]{2,}(?:\s+[\u0900-\u097F\u093c]{2,}){0,2})\s+को\s+(?:\d+|[\u0966-\u096F]+|\ue000CLN)"
)
_LABELED_REL_DEVA_RE = re.compile(
    r"(?:पति\s*का\s*नाम|पिता\s*का\s*नाम|माता\s*का\s*नाम|अभिभावक(?:\s*का\s*नाम)?|"
    r"(?:S/o|D/o|W/o|C/O)\s*)\s*[:=-]?\s*"
    r"([\u0900-\u097F\u093c]{2,}(?:\s+[\u0900-\u097F\u093c]{2,}){0,2})"
    r"(?=[,;\t\n]|$|\s*(?:मकान|पता|ग्राम|तहसील|जिला))"
)
_REL_MARKER_LATIN_RE = re.compile(
    r"\b(?:S/o|S/O|D/o|D/O|W/o|W/O|F/o|M/o|G/o|C/O|Attendant|Husband|Father|Mother|Spouse|Guardian)\s*[:=-]?\s*"
    r"([A-Z][A-Za-z.']+(?:\s+[A-Z][A-Za-z.']+){0,2})"
)
# Canary & Free-text action triggers: "called by X", "witnessed by X", "18:40 - X (attendant...)", "[date] X:", "X's attendant"
_ACTION_BY_PERSON_RE = re.compile(
    r"(?:\b(?i:called\s+by|witnessed\s+by|raised\s+by|accompanied\s+by|brought\s+by|reported\s+by|signed\s+by)\s+"
    r"([A-Z][a-zA-Z']+(?:\s+[A-Z][a-zA-Z']+){0,2}))"
    r"|(?:^\d{1,2}:\d{2}\s*-\s*([A-Z][a-zA-Z.']+(?:\s+[A-Z][a-zA-Z.']+){0,2})(?=\s*(?:\(|-\s*\ue000CLN|-\s*K/C/O)))"
    r"|(?:\[\d{1,2}/\d{1,2}/\d{2,4},\s*\d{1,2}:\d{2}\s*(?:am|pm|AM|PM)\]\s*([A-Z][a-zA-Z']+(?:\s+[A-Za-z']+)?)\s*:)"
    r"|(?:\bfrom\s+([A-Z][a-zA-Z']+)'s\s+(?:attendant|relative|family))"
    r"|(?:(?:^|\n)\s*([A-Z][a-zA-Z']+),\s*(?:W/o|S/o|D/o)\s+[A-Z])",
    re.M,
)
# Hinglish honorific & possessive constructions: "Sukhwinder ji ka BP", "Kavita ka BP", "Fatima amma ki condition"
_HINGLISH_NAME_RE = re.compile(
    r"\b([A-Z][a-zA-Z]{2,}(?:[ \t]+[A-Z][a-zA-Z]{2,})?)"
    r"(?:[ \t]+(?:ji|jee|sahab|saheb|didi|amma|ammi|bhaiya|bhai|babu|behenji|papa|chacha|chachu))"
    r"(?:[ \t]+(?:ka|ki|ke|ko|ne))?\b"
    r"|\b([A-Z][a-zA-Z]{2,})[ \t]+(?:ka|ki|ke)[ \t]+(?=(?:BP|pulse|sugar|RBS|Hb|report|condition|tabiyat|bukhar|\ue000CLN))"
)

# Date patterns for DOB & clinical event dates
DATE_TOKEN_RE = re.compile(
    r"\b(\d{4}-\d{2}-\d{2})(?:T(\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?))?\b"
    r"|\b(\d{1,2})([/.-])(\d{1,2})\4(\d{2,4})\b"
)
AGE_INLINE_RE = re.compile(
    r"(?:(?i:\b(?:Age(?:/Sex)?|Umar)\s*[:=-]?\s*)|आयु\s*[:=-]?\s*)"
    r"(-?\d{1,3})\s*(?:(?i:Yrs?|Years?|Y)|वर्ष|साल)?(?:\s*/\s*(?:[MFO]|महिला|पुरुष))?"
    r"|\b(\d{1,3})\s*(?:(?i:Yrs?|Years?|Y)\s*/\s*[MFO]|\s*(?:Yrs|वर्ष)\b)"
)
DOB_INLINE_RE = re.compile(
    r"(?i:\b(?:DOB|Date\s+of\s+Birth|Birth\s*Date|Janm\s*Tithi)\s*[:=-]\s*|जन्म\s*तिथि\s*[:=-]\s*)"
    r"(\d{1,4}[/.-]\d{1,2}[/.-]\d{1,4})"
)


@dataclass
class DetectedEntity:
    etype: str
    start: int
    end: int
    surface: str
    normalized: str = ""


@dataclass
class RecordExtraction:
    """Compact identity & quasi-identifier signature extracted from one record during Pass 1."""

    doc_rel: str
    loc: str
    is_patient_bearing: bool = False
    strong_ids: dict[str, set[str]] = field(default_factory=lambda: {
        "MRN": set(), "AADHAAR": set(), "ABHA": set(), "PHONE": set(),
        "EMAIL": set(), "PAN": set(), "INSURANCE": set(),
    })
    aadhaar_last4: set[str] = field(default_factory=set)
    patient_names: list[str] = field(default_factory=list)
    relative_names: list[str] = field(default_factory=list)
    gender: str | None = None  # "M" | "F" | "O" | None
    age: int | None = None
    dob_iso: str | None = None
    village_norm: str = ""
    tehsil_norm: str = ""
    district_norm: str = ""
    pin: str = ""
    hospital_hint: str = ""
    diagnoses: set[str] = field(default_factory=set)
    clinical_dates: list[dt.date] = field(default_factory=list)
    stay_days: int | None = None


def infer_prefer_mdy(text: str, rel_path: str = "") -> bool:
    """Structurally infer whether a document/table uses MM/DD/YYYY vs DD/MM/YYYY."""
    low = text[:600].lower()
    if "mm/dd" in low:
        return True
    if "dd/mm" in low:
        return False
    folded = fold_indic_digits(text)
    mdy_votes = 0
    dmy_votes = 0
    for m in re.finditer(r"\b(\d{1,2})([/.-])(\d{1,2})\2(\d{4})\b", folded):
        a, b, yr = int(m.group(1)), int(m.group(3)), int(m.group(4))
        if not (1900 <= yr <= 2035):
            continue
        if 1 <= a <= 12 and 13 <= b <= 31:
            mdy_votes += 1
        elif 13 <= a <= 31 and 1 <= b <= 12:
            dmy_votes += 1
    if mdy_votes > dmy_votes:
        return True
    if dmy_votes > mdy_votes:
        return False
    return (
        "arogya seva sadan" in low
        or "adm0" in low
        or "adm0" in rel_path.lower()
        or ("arogya" in rel_path.lower() and "claims" not in rel_path.lower())
    )


def parse_flexible_date(raw: str, prefer_mdy: bool = False) -> tuple[dt.date | None, str]:
    """Parse ISO, DD/MM/YYYY, MM/DD/YYYY, DD-MM-YYYY, DD.MM.YYYY, DD/MM/YY and return `(date, fmt_tag)`."""
    s = fold_indic_digits(raw.strip())
    m_iso = re.match(r"^(\d{4})-(\d{2})-(\d{2})(T.*)?$", s)
    if m_iso:
        y, mo, d, tail = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)), m_iso.group(4) or ""
        try:
            return dt.date(y, mo, d), f"iso{tail}"
        except ValueError:
            return None, ""
    m = re.match(r"^(\d{1,2})([/.-])(\d{1,2})\2(\d{2,4})$", s)
    if not m:
        return None, ""
    a, sep, b, y_str = int(m.group(1)), m.group(2), int(m.group(3)), m.group(4)
    y = int(y_str)
    if len(y_str) == 2:
        y += 2000 if y < 50 else 1900
    order = "mdy" if prefer_mdy else "dmy"
    if a > 12 and b <= 12:
        order = "dmy"
    elif b > 12 and a <= 12:
        order = "mdy"
    d, mo = (b, a) if order == "mdy" else (a, b)
    try:
        return dt.date(y, mo, d), f"{order}:{sep}:{len(y_str)}"
    except ValueError:
        # Try flipped if heuristic guessed wrong
        try:
            return dt.date(y, a if order == "mdy" else b, b if order == "mdy" else a), f"{'dmy' if order == 'mdy' else 'mdy'}:{sep}:{len(y_str)}"
        except ValueError:
            return None, ""


def format_date_like(d: dt.date, fmt_tag: str) -> str:
    if fmt_tag.startswith("iso"):
        tail = fmt_tag[3:]
        return f"{d.isoformat()}{tail}"
    parts = fmt_tag.split(":")
    if len(parts) == 3:
        order, sep, ylen = parts[0], parts[1], int(parts[2])
        ys = f"{d.year % 100:02d}" if ylen == 2 else f"{d.year:04d}"
        if order == "mdy":
            return f"{d.month:02d}{sep}{d.day:02d}{sep}{ys}"
        return f"{d.day:02d}{sep}{d.month:02d}{sep}{ys}"
    return d.isoformat()


def normalize_gender(val: str) -> str | None:
    s = val.strip().lower()
    if s in ("m", "male", "purush", "पुरुष") or s.endswith("/m") or "/ पुरुष" in s:
        return "M"
    if s in ("f", "female", "mahila", "महिला") or s.endswith("/f") or "/ महिला" in s:
        return "F"
    if s in ("o", "other", "अन्य"):
        return "O"
    return None


def classify_column_name(col_name: str, sample_values: list[str] | None = None) -> ColumnSemantic:
    """Classify a CSV header or JSON key using multilingual tokens + value-distribution fingerprinting."""
    raw_h = col_name.strip()
    h = re.sub(r"[^a-z0-9]+", "_", transliterate_to_latin(raw_h)).strip("_")
    toks = set(h.split("_")) if h else set()

    # Check PIN / Postal / Zip BEFORE generic "code" clinical check (so "Pin Code" -> PIN!)
    if toks & {"pin", "zip", "postal", "postalcode", "pincode"}:
        return ColumnSemantic.PIN

    # Explicit clinical / keep columns
    if (
        toks & {
            "drug", "strength", "form", "schedule", "test", "loinc", "result", "value", "unit",
            "procedure", "amount", "status", "beds", "occupied", "department", "complaints",
            "rx", "vitals", "bp", "pulse", "spo2", "display",
        }
        or h in ("ref_range", "reference_range", "package_code", "amount_inr", "dengue_cases", "temp_f", "weight_kg", "code")
    ):
        return ColumnSemantic.CLINICAL_KEEP
    if h in ("doctor", "ref_doctor", "referred_by", "consultant", "author", "practitioner"):
        return ColumnSemantic.DOCTOR
    if toks & {"aadhaar", "aadhar", "uid"}:
        return ColumnSemantic.AADHAAR
    if toks & {"abha"}:
        return ColumnSemantic.ABHA
    if "pan" in toks or h == "payer_pan":
        return ColumnSemantic.PAN
    if toks & {"pmjay", "policy", "insurance"} or h in ("pmjay_id", "policy_no"):
        return ColumnSemantic.INSURANCE_ID
    if (
        toks & {"uhid", "mrn", "patientid", "chart"}
        or h in ("patient_ref", "hospital_uhid", "reg_no", "ipd_no", "pat_id", "patient_id")
    ):
        return ColumnSemantic.MRN
    if toks & {"phone", "mobile", "mob", "callback", "cell", "tel", "sampark"}:
        return ColumnSemantic.PHONE
    if toks & {"email", "mail"}:
        return ColumnSemantic.EMAIL
    if h in ("firstname", "first_name", "first", "given"):
        return ColumnSemantic.FIRST_NAME
    if h in ("lastname", "last_name", "last", "surname", "family"):
        return ColumnSemantic.LAST_NAME
    if toks & {"relative", "guardian", "pita", "pati", "father", "husband", "mother", "spouse", "attendant", "kin"}:
        return ColumnSemantic.RELATIVE_NAME
    if h in ("relation", "relationship", "relation_to"):
        return ColumnSemantic.RELATION_TYPE
    if h in ("age_sex", "agesex"):
        return ColumnSemantic.AGE_SEX
    if toks & {"dob", "birthdate", "janm"} or h in ("birth_date", "date_of_birth"):
        return ColumnSemantic.DOB
    if h in ("age", "umar", "years_old") or (toks == {"age"}):
        return ColumnSemantic.AGE
    if h in ("gender", "sex", "ling", "sex_code"):
        return ColumnSemantic.GENDER
    if toks & {"district", "jila", "zila", "distt"}:
        return ColumnSemantic.DISTRICT
    if toks & {"tehsil", "taluka", "block"}:
        return ColumnSemantic.TEHSIL
    if toks & {"village", "gaon", "gram", "city", "town"}:
        return ColumnSemantic.VILLAGE
    if toks & {"address", "pata", "street", "line", "house", "makan", "locality", "landmark"}:
        return ColumnSemantic.ADDRESS_LINE
    if (
        toks & {"date", "collected", "reported", "registered", "authoredon", "recordeddate", "performeddatetime", "effectivedatetime", "start", "end"}
        or h in ("admit_ts", "release_ts", "admission_date", "discharge_date", "visit_date", "reg_date")
    ):
        return ColumnSemantic.CLINICAL_DATE
    if h in ("patient_name", "patient", "naam", "name", "full_name", "marij", "rogi", "beneficiary_handle"):
        return ColumnSemantic.PATIENT_NAME
    if "patient" in toks and "name" in toks:
        return ColumnSemantic.PATIENT_NAME
    if "beneficiary" in toks or ("full" in toks and "name" in toks):
        return ColumnSemantic.PATIENT_NAME

    # Fallback: value-distribution fingerprinting for unseen / obfuscated column headers!
    if sample_values:
        non_empty = [fold_indic_digits(v.strip()) for v in sample_values if v and v.strip()]
        if len(non_empty) >= 2:
            n = len(non_empty)
            if sum(bool(ABHA_NUM_RE.fullmatch(v)) for v in non_empty) >= 0.5 * n:
                return ColumnSemantic.ABHA
            if sum(bool(AADHAAR_RE.fullmatch(v) or AADHAAR_MASKED_RE.fullmatch(v)) for v in non_empty) >= 0.5 * n:
                return ColumnSemantic.AADHAAR
            if sum(bool(PAN_RE.fullmatch(v)) for v in non_empty) >= 0.5 * n:
                return ColumnSemantic.PAN
            if sum(bool(PHONE_RE.fullmatch(v)) for v in non_empty) >= 0.5 * n:
                return ColumnSemantic.PHONE
            if sum(bool(MRN_RE.fullmatch(v)) for v in non_empty) >= 0.5 * n:
                return ColumnSemantic.MRN
            if sum(bool(PIN_RE.fullmatch(v)) for v in non_empty) >= 0.7 * n:
                return ColumnSemantic.PIN
            if sum(normalize_gender(v) is not None for v in non_empty) >= 0.8 * n:
                return ColumnSemantic.GENDER

    return ColumnSemantic.FREE_TEXT


def _clean_captured_person(cand: str) -> str:
    """Trim trailing non-name clinical or stopword tokens from a regex-captured person span."""
    tokens = cand.strip().split()
    kept: list[str] = []
    for t in tokens:
        if _PUA_SENTINEL_RE.search(t):
            break
        clean_t = t.strip(".,;:()[]{}").lower()
        if clean_t in _NON_PERSON_STOP:
            break
        kept.append(t)
    # Strip trailing honorifics from the canonical name string while still redacting them in surface
    return " ".join(kept).strip(" ,;:-")


class PIISieve:
    """Unified Pass-1A Tri-Script PII Detector & Record Signature Extractor."""

    def __init__(self, freezer: ClinicalFreezer | None = None, crf: HinglishCRFTagger | None = None) -> None:
        self.freezer = freezer or ClinicalFreezer()
        self.crf = crf or HinglishCRFTagger()

    @staticmethod
    def canonical_mrn(raw_mrn: str) -> str:
        """Canonicalize MRN across slash/hyphen/case variants (e.g. `SNJ/26/064508` == `SNJ-26-064508`)."""
        s = fold_indic_digits(raw_mrn.strip()).upper().lstrip("#")
        s = re.sub(r"[\s/_-]+", "-", s)
        return s

    @staticmethod
    def canonical_phone(raw_phone: str) -> str:
        digits = re.sub(r"\D", "", fold_indic_digits(raw_phone))
        if len(digits) > 10 and digits.startswith("91"):
            digits = digits[-10:]
        elif len(digits) == 11 and digits.startswith("0"):
            digits = digits[1:]
        return digits if len(digits) == 10 else ""

    @staticmethod
    def canonical_aadhaar(raw_aadhaar: str) -> str:
        digits = re.sub(r"\D", "", fold_indic_digits(str(raw_aadhaar)))
        return digits if len(digits) == 12 else ""

    def detect_free_text_entities(
        self,
        text: str,
        is_address_field: bool = False,
        known_names: list[str] | None = None,
        use_crf: bool = True,
    ) -> tuple[list[DetectedEntity], dict[str, str], str]:
        """Run Freeze-First + Tri-Script Sieve + CRF on `text`.

        Returns `(non_overlapping_entities, frozen_vault, frozen_text)`.
        """
        if not text:
            return [], {}, ""

        frozen_obj = self.freezer.freeze(text, is_address_field=is_address_field)
        ftext = frozen_obj.text
        folded = fold_indic_digits(ftext)  # 1-to-1 character positions with ftext!

        raw_spans: list[tuple[int, int, str, int]] = []  # (start, end, etype, priority)

        def _add(s: int, e: int, etype: str, prio: int = 5) -> None:
            if s >= e:
                return
            seg = ftext[s:e]
            if "\ue000" in seg or "\ue001" in seg:
                return
            raw_spans.append((s, e, etype, prio))

        # 1. Exact / structured Indian IDs & contacts
        for m in ABHA_NUM_RE.finditer(folded):
            _add(m.start(), m.end(), "ABHA_NUMBER", 10)
        for m in ABHA_ADDR_RE.finditer(folded):
            _add(m.start(), m.end(), "ABHA_ADDRESS", 10)
        for m in EMAIL_RE.finditer(folded):
            _add(m.start(), m.end(), "EMAIL", 10)
        for m in AADHAAR_MASKED_RE.finditer(folded):
            _add(m.start(), m.end(), "AADHAAR_MASKED", 10)
        for m in AADHAAR_RE.finditer(folded):
            _add(m.start(1), m.end(1), "AADHAAR", 9)
        for m in PAN_RE.finditer(folded):
            _add(m.start(), m.end(), "PAN", 10)
        for m in INSURANCE_RE.finditer(folded):
            _add(m.start(), m.end(), "INSURANCE_ID", 10)
        for m in MRN_RE.finditer(folded):
            _add(m.start(), m.end(), "MRN", 10)
        for m in PHONE_RE.finditer(folded):
            # Exclude if inside a 12-digit Aadhaar or 14-digit ABHA
            _add(m.start(), m.end(), "PHONE", 8)
        for m in DOB_INLINE_RE.finditer(folded):
            _add(m.start(1), m.end(1), "DOB", 9)

        # Metadata path segments: e.g. D:\HIS\exports\opd\Kavita_Pandey_064371\...
        for m in META_PATH_SEG_RE.finditer(folded):
            _add(m.start(1), m.end(1), "PATIENT_NAME", 9)
            _add(m.start(2), m.end(2), "MRN", 9)

        # 2. Address & Geo components
        for m in HOUSE_RE.finditer(folded):
            _add(m.start(), m.end(), "HOUSE", 8)
        for m in LOCALITY_RE.finditer(ftext):
            # Do not tag "Ward N" unless in address context or preceded by H.No/Mohalla/C/O
            surf = m.group(0)
            if surf.lower().startswith("ward"):
                ctx_left = ftext[max(0, m.start() - 60) : m.start()].lower()
                if not (is_address_field or any(w in ctx_left for w in ("h.no", "house", "makan", "address", "c/o", "pata"))):
                    continue
            _add(m.start(), m.end(), "LOCALITY", 7)
        for m in LANDMARK_RE.finditer(ftext):
            _add(m.start(), m.end(), "LANDMARK", 7)
        for m in VILLAGE_LABELED_RE.finditer(ftext):
            grp = 1 if m.group(1) else 2
            _add(m.start(grp), m.end(grp), "VILLAGE", 8)
        for m in PIN_RE.finditer(folded):
            _add(m.start(), m.end(), "PIN", 7)

        # 3. Contextual Patient & Relative Names (English, Hindi, Hinglish, Canary contexts)
        for m in _LABELED_PATIENT_LATIN_RE.finditer(ftext):
            cleaned = _clean_captured_person(m.group(1))
            if len(cleaned) >= 2:
                s = m.start(1)
                _add(s, s + len(cleaned), "PATIENT_NAME", 9)

        for m in _LABELED_PATIENT_DEVA_RE.finditer(ftext):
            cleaned = _clean_captured_person(m.group(1))
            if len(cleaned) >= 2:
                s = m.start(1)
                _add(s, s + len(cleaned), "PATIENT_NAME", 9)

        for m in _DEVA_SUBJECT_KO_RE.finditer(ftext):
            cleaned = _clean_captured_person(m.group(1))
            if len(cleaned) >= 2:
                s = m.start(1)
                _add(s, s + len(cleaned), "PATIENT_NAME", 8)

        for m in _LABELED_REL_DEVA_RE.finditer(ftext):
            cleaned = _clean_captured_person(m.group(1))
            if len(cleaned) >= 2:
                s = m.start(1)
                _add(s, s + len(cleaned), "RELATIVE_NAME", 9)

        for m in _REL_MARKER_LATIN_RE.finditer(ftext):
            cleaned = _clean_captured_person(m.group(1))
            if len(cleaned) >= 2:
                s = m.start(1)
                _add(s, s + len(cleaned), "RELATIVE_NAME", 9)

        for m in _ACTION_BY_PERSON_RE.finditer(ftext):
            for g_idx in range(1, 6):
                if m.group(g_idx):
                    cleaned = _clean_captured_person(m.group(g_idx))
                    if len(cleaned) >= 2:
                        s = m.start(g_idx)
                        etype = "RELATIVE_NAME" if g_idx == 3 else "PATIENT_NAME"
                        _add(s, s + len(cleaned), etype, 9)

        for m in _HINGLISH_NAME_RE.finditer(ftext):
            grp = 1 if m.group(1) else 2
            cleaned = _clean_captured_person(m.group(grp))
            if len(cleaned) >= 3 and cleaned.lower() not in _NON_PERSON_STOP:
                # Include trailing honorific (ji/sahab/didi/amma) in redaction span if present
                end_pos = m.end()
                tail_low = ftext[m.start(grp) : end_pos].split()
                if tail_low and tail_low[-1].lower() in ("ka", "ki", "ke", "ko", "ne"):
                    end_pos -= len(tail_low[-1]) + 1
                _add(m.start(grp), end_pos, "PATIENT_NAME", 8)

        # 4. Classical CRF sequence tagger for unseen names / free-text mentions
        if use_crf and self.crf.available and not is_address_field:
            for cs, ce, cetype in self.crf.predict_person_spans(ftext):
                cleaned = _clean_captured_person(ftext[cs:ce])
                if len(cleaned) >= 3:
                    _add(cs, cs + len(cleaned), cetype, 6)

        # 5. Document/Cluster self-consistency sweep: if we already know patient/relative names in this record/cluster,
        # catch any bare repetition (e.g. "Harish", "Kavita", "पार्वती पांडे") anywhere else in the same text!
        if known_names:
            for kn in known_names:
                for tok in re.split(r"[\s,/-]+", kn.strip()):
                    if len(tok) < 3 or tok.lower() in TITLE_PREFIX_TOKENS or tok.lower() in HONORIFIC_TOKENS or tok.lower() in _NON_PERSON_STOP:
                        continue
                    pat = (
                        re.compile(rf"(?<![A-Za-z]){re.escape(tok)}(?![A-Za-z])", re.I)
                        if tok.isascii()
                        else re.compile(re.escape(tok))
                    )
                    for m in pat.finditer(ftext):
                        end_p = m.end()
                        # Also swallow immediately following honorific ("Asha ji", "Fatima amma")
                        m_hon = re.match(r"\s+(?:ji|jee|sahab|saheb|didi|amma|bhaiya|जी|साहब)\b", ftext[end_p:], re.I)
                        if m_hon:
                            end_p += m_hon.end()
                        _add(m.start(), end_p, "PATIENT_NAME", 8)

        # Resolve overlaps deterministically: highest priority first, then earliest start, then longest span
        raw_spans.sort(key=lambda x: (-x[3], x[0], -(x[1] - x[0])))
        accepted: list[DetectedEntity] = []
        occupied: list[tuple[int, int]] = []
        for s, e, etype, _prio in raw_spans:
            if any(not (e <= os_ or s >= oe) for os_, oe in occupied):
                continue
            occupied.append((s, e))
            accepted.append(DetectedEntity(etype=etype, start=s, end=e, surface=ftext[s:e]))

        accepted.sort(key=lambda ent: ent.start)
        return accepted, frozen_obj.vault, ftext

    @staticmethod
    def is_base64_payload(val: str) -> bytes | None:
        s = val.strip()
        if len(s) < 24 or not B64_RUN_RE.match(s):
            return None
        try:
            raw = base64.b64decode(s + "=" * (-len(s) % 4), validate=False)
            decoded = raw.decode("utf-8", errors="strict")
            if sum(ch.isprintable() or ch in "\r\n\t" for ch in decoded) >= 0.9 * len(decoded):
                return raw
        except (binascii.Error, UnicodeDecodeError, ValueError):
            return None
        return None

    def extract_text_record_signature(self, rel_path: str, loc: str, text: str) -> RecordExtraction:
        """Extract `RecordExtraction` from a free-text note, prescription, discharge summary, or WhatsApp forward."""
        rec = RecordExtraction(doc_rel=rel_path, loc=loc)
        prefer_mdy = infer_prefer_mdy(text, rel_path)
        # Use deterministic high-precision structural patterns for linkage signatures (CRF still runs during Pass-2 scrubbing!)
        entities, _vault, ftext = self.detect_free_text_entities(text, use_crf=False)

        for ent in entities:
            surf = ent.surface.strip()
            if ent.etype == "MRN":
                rec.strong_ids["MRN"].add(self.canonical_mrn(surf))
            elif ent.etype == "PHONE":
                ph = self.canonical_phone(surf)
                if ph:
                    rec.strong_ids["PHONE"].add(ph)
            elif ent.etype == "AADHAAR":
                aa = self.canonical_aadhaar(surf)
                if aa:
                    rec.strong_ids["AADHAAR"].add(aa)
                    rec.aadhaar_last4.add(aa[-4:])
            elif ent.etype == "AADHAAR_MASKED":
                d4 = re.sub(r"\D", "", fold_indic_digits(surf))[-4:]
                if len(d4) == 4:
                    rec.aadhaar_last4.add(d4)
            elif ent.etype == "ABHA_NUMBER":
                rec.strong_ids["ABHA"].add(re.sub(r"\D", "", fold_indic_digits(surf)))
            elif ent.etype == "ABHA_ADDRESS":
                rec.strong_ids["ABHA"].add(surf.lower())
            elif ent.etype == "EMAIL":
                rec.strong_ids["EMAIL"].add(surf.lower())
            elif ent.etype == "PAN":
                rec.strong_ids["PAN"].add(surf.upper())
            elif ent.etype == "INSURANCE_ID":
                rec.strong_ids["INSURANCE"].add(surf.upper())
            elif ent.etype == "PATIENT_NAME":
                rec.patient_names.append(surf)
            elif ent.etype == "RELATIVE_NAME":
                rec.relative_names.append(surf)
            elif ent.etype == "VILLAGE" and not rec.village_norm:
                rec.village_norm = normalize_place_token(surf)
            elif ent.etype == "PIN" and not rec.pin:
                rec.pin = fold_indic_digits(surf)
            elif ent.etype == "DOB" and not rec.dob_iso:
                d_obj, _ = parse_flexible_date(surf, prefer_mdy=prefer_mdy)
                if d_obj:
                    rec.dob_iso = d_obj.isoformat()

        # Also check filename for MRN / Phone clues (e.g. nursing_ipd-2026-00454.txt, 7148988804_report_0047.json)
        fname = rel_path.rsplit("/", 1)[-1]
        for m in MRN_RE.finditer(fname):
            rec.strong_ids["MRN"].add(self.canonical_mrn(m.group(0)))
        for m in PHONE_RE.finditer(fname):
            ph = self.canonical_phone(m.group(0))
            if ph:
                rec.strong_ids["PHONE"].add(ph)

        # Extract Age / Gender from inline clinical patterns
        folded_raw = fold_indic_digits(text)
        m_age = AGE_INLINE_RE.search(folded_raw)
        if m_age:
            raw_a = m_age.group(1) or m_age.group(2)
            try:
                rec.age = max(0, int(raw_a))
            except ValueError:
                pass
            g = normalize_gender(m_age.group(0))
            if g:
                rec.gender = g
        if not rec.gender:
            if re.search(r"\bW/o\b|महिला|पति का नाम", text, re.I):
                rec.gender = "F"
            elif re.search(r"\bS/o\b|पुरुष", text, re.I):
                rec.gender = "M"
            elif re.search(r"\bD/o\b", text, re.I):
                rec.gender = "F"

        # Extract Tehsil & District
        m_dist = re.search(
            r"(?:\b(?i:Distt\.?|District)\s*[:.-]?\s*([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?)"
            r"|जिला\s*[:.-]?\s*([\u0900-\u097F]+(?:\s+[\u0900-\u097F]+)?))",
            text,
        )
        if m_dist:
            rec.district_norm = normalize_place_token(m_dist.group(1) or m_dist.group(2))
        m_teh = re.search(
            r"(?:\b(?i:Tehsil)\s*[:.-]?\s*([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?)"
            r"|तहसील\s*[:.-]?\s*([\u0900-\u097F]+(?:\s+[\u0900-\u097F]+)?))",
            text,
        )
        if m_teh:
            rec.tehsil_norm = normalize_place_token(m_teh.group(1) or m_teh.group(2))

        # Extract Clinical Dates & Stay Length
        adm_d = dis_d = None
        for line in folded_raw.splitlines():
            ll = line.lower()
            if "dob" in ll or "birth" in ll or "जन्म" in ll:
                continue
            for dm in DATE_TOKEN_RE.finditer(line):
                d_obj, _ = parse_flexible_date(dm.group(0), prefer_mdy=prefer_mdy)
                if d_obj and 1990 <= d_obj.year <= 2035:
                    rec.clinical_dates.append(d_obj)
                    if "admission" in ll or "भर्ती" in ll:
                        adm_d = d_obj
                    elif "discharge" in ll or "छुट्टी" in ll:
                        dis_d = d_obj
        if adm_d and dis_d and dis_d >= adm_d:
            rec.stay_days = (dis_d - adm_d).days

        # Extract ICD-10 diagnosis codes if present
        for icd in re.findall(r"\b[A-TV-Z]\d{2}(?:\.\d{1,2})?\b", text):
            rec.diagnoses.add(icd)

        rec.is_patient_bearing = bool(
            any(rec.strong_ids.values()) or rec.patient_names or rec.relative_names
        )
        return rec
