"""Chaos-resilient file reader, encoding recovery, shifted-CSV realigner, and quarantine gate."""
from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    from charset_normalizer import from_bytes as _cn_from_bytes
except ImportError:  # pragma: no cover
    _cn_from_bytes = None

from raksha.security.vault import sha256_bytes

SUPPORTED_EXTENSIONS = {".csv", ".tsv", ".json", ".jsonl", ".txt", ".log", ".md"}
BINARY_EXTENSIONS = {
    ".pdf", ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".webp",
    ".xml", ".cda", ".hl7", ".html", ".htm", ".zip", ".gz", ".tar",
    ".docx", ".xlsx", ".pptx", ".parquet", ".avro", ".orc", ".bin", ".dat",
}

# Undefined bytes in Windows-1252 (indicate arbitrary binary / corrupt UTF-8 stream)
_CP1252_UNDEFINED = frozenset({0x81, 0x8D, 0x8F, 0x90, 0x9D})

# Top-level JSON list keys that represent sub-components of a single document rather than patient rows
_SINGLE_DOC_ARRAY_KEYS = frozenset({
    "panels", "sections", "wards", "entry", "diagnosis", "rx", "medications",
    "results_summary", "components", "attachments", "coding", "identifier",
    "telecom", "address", "name", "contact", "qualification", "location",
    "tickets", "alerts", "notes_list", "history",
})

# Keys inside an element dict that strongly indicate each list item is an individual patient/encounter record
_RECORD_ITEM_CLUE_KEYS = frozenset({
    "uhid", "patient_ref", "patient_name", "patient", "mrn", "reg_no",
    "patient_id", "visit_id", "sample_id", "bill_no", "claim_id", "ipd_no",
    "aadhaar", "aadhar_no", "abha", "mobile", "phone", "dob", "birthDate",
})

_PIN_RE = re.compile(r"^\s*[1-9]\d{5}\s*$")
_SEX_RE = re.compile(r"^\s*(?:m|f|o|male|female|other|पुरुष|महिला|अन्य)\s*$", re.I)
_AGE_RE = re.compile(r"^\s*-?\d{1,3}(?:\s*(?:yrs?|years?|y|वर्ष|साल)(?:\s*/\s*[mfo])?)?\s*$", re.I)
_DATE_RE = re.compile(r"^\s*\d{1,4}[/.-]\d{1,2}[/.-]\d{1,4}(?:[T\s]\d{1,2}:\d{2}(?::\d{2})?.*)?\s*$")
_PHONE_RE = re.compile(r"^\s*(?:\+?91[\s-]?)?0?[6-9][\d\s-]{8,12}\s*$")
_NUM_RE = re.compile(r"^\s*-?\d+(?:\.\d+)?\s*$")


@dataclass
class IngestedDocument:
    rel_path: str
    input_sha256: str
    status: str  # "ok" | "quarantined"
    quarantine_reason: str | None = None
    doc_format: str = "text"  # "csv" | "tsv" | "json_doc" | "json_records" | "fhir" | "text"
    encoding: str = "utf-8"
    delimiter: str = ","
    raw_text: str = ""
    csv_header: list[str] = field(default_factory=list)
    csv_rows: list[list[str]] = field(default_factory=list)
    json_data: Any = None
    json_record_key: str | None = None


def _check_json_depth(text: str, max_depth: int) -> bool:
    """Iterative O(N) JSON nesting depth check (never triggers Python RecursionError)."""
    depth = 0
    in_str = False
    esc = False
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch in "{[":
                depth += 1
                if depth > max_depth:
                    return False
            elif ch in "}]":
                depth = max(0, depth - 1)
    return True


def _has_corrupt_binary_signatures(raw: bytes) -> str | None:
    """Return quarantine reason if raw bytes contain binary headers or mid-stream corruption."""
    head = raw[:64].lstrip()
    if head.startswith(b"%PDF-"):
        return "unsupported_pdf"
    if raw.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n", b"GIF87a", b"GIF89a", b"PK\x03\x04")):
        return "unsupported_binary_media"
    if head.startswith((b"<?xml", b"<ClinicalDocument", b"<hl7", b"<!DOCTYPE html", b"<html")):
        return "unsupported_xml_or_html"

    # Check UTF-16 BOM at start vs mid-stream corruption
    is_utf16_bom = raw.startswith((b"\xff\xfe", b"\xfe\xff"))
    if not is_utf16_bom:
        if b"\x00" in raw:
            return "corrupt_nul_bytes"
        # Mid-stream UTF-16 BOM / raw 0xFF 0xFE injection (e.g. corrupt_bytes_note.txt)
        if b"\xff\xfe" in raw or b"\xfe\xff" in raw:
            return "corrupt_byte_sequence"
        for b in raw:
            if b < 0x20 and b not in (0x09, 0x0A, 0x0D, 0x0C):
                return "corrupt_control_bytes"
    return None


def _decode_bytes(raw: bytes, quarantine_corrupt: bool = True) -> tuple[str | None, str, str | None]:
    """Return (decoded_text, encoding_name, error_reason)."""
    if raw.startswith(b"\xef\xbb\xbf"):
        try:
            return raw[3:].decode("utf-8", errors="strict"), "utf-8-sig", None
        except UnicodeDecodeError:
            return None, "", "invalid_utf8_bom"

    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return raw.decode("utf-16", errors="strict"), "utf-16", None
        except UnicodeDecodeError:
            return None, "", "invalid_utf16"

    try:
        return raw.decode("utf-8", errors="strict"), "utf-8", None
    except UnicodeDecodeError:
        pass

    if quarantine_corrupt and any(b in _CP1252_UNDEFINED for b in raw):
        return None, "", "corrupt_non_cp1252_bytes"

    # Check if bytes are clean Windows-1252 (typical legacy hospital CSV export)
    try:
        decoded_1252 = raw.decode("cp1252", errors="strict")
        # Guard against UTF-8 mojibake mixed with invalid continuation bytes
        if quarantine_corrupt and ("\ufffd" in decoded_1252 or "ÿ" in decoded_1252 or "þ" in decoded_1252):
            return None, "", "corrupt_mojibake_bytes"
        return decoded_1252, "cp1252", None
    except UnicodeDecodeError:
        pass

    if _cn_from_bytes is not None:
        best = _cn_from_bytes(raw).best()
        if best is not None and best.encoding:
            return str(best), best.encoding, None

    return None, "", "undecodable_text"


def _cell_matches_profile(val: str, profile: str) -> float:
    v = val.strip()
    if not v:
        return 0.4
    if profile == "pin":
        return 1.0 if _PIN_RE.match(v) else -1.0
    if profile == "sex":
        return 1.0 if _SEX_RE.match(v) else -1.0
    if profile == "age":
        return 1.0 if _AGE_RE.match(v) else -0.8
    if profile == "date":
        return 1.0 if _DATE_RE.match(v) else -0.8
    if profile == "phone":
        return 1.0 if _PHONE_RE.match(v) else -0.8
    if profile == "num":
        return 1.0 if _NUM_RE.match(v) else -0.6
    return 0.2


def _infer_col_profiles(header: list[str], rows: list[list[str]]) -> list[str]:
    k = len(header)
    profiles = ["text"] * k
    clean_rows = [r for r in rows if len(r) == k][:100]
    for j in range(k):
        h = header[j].strip().lower()
        if any(w in h for w in ("pin", "zip", "postal")):
            profiles[j] = "pin"
            continue
        if h in ("sex", "gender", "ling") or "gender" in h:
            profiles[j] = "sex"
            continue
        if h in ("age", "umar"):
            profiles[j] = "age"
            continue
        if any(w in h for w in ("date", "dob", "tithi", "collected", "reported", "registered")):
            profiles[j] = "date"
            continue
        if any(w in h for w in ("phone", "mobile", "contact", "mob")):
            profiles[j] = "phone"
            continue
        non_empty = [r[j].strip() for r in clean_rows if r[j].strip()]
        if len(non_empty) >= 3:
            for cand, rx in (
                ("pin", _PIN_RE),
                ("sex", _SEX_RE),
                ("date", _DATE_RE),
                ("phone", _PHONE_RE),
                ("num", _NUM_RE),
            ):
                if sum(bool(rx.match(x)) for x in non_empty) >= 0.75 * len(non_empty):
                    profiles[j] = cand
                    break
    return profiles


def _realign_csv_rows(header: list[str], body: list[list[str]], delimiter: str) -> list[list[str]]:
    """ deterministically repair shifted CSV rows caused by unquoted commas in address/notes."""
    k = len(header)
    if k == 0:
        return body
    profiles = _infer_col_profiles(header, body)
    text_like_cols = [
        j for j, h in enumerate(header)
        if profiles[j] == "text" and any(
            w in h.lower() for w in ("address", "pata", "street", "note", "remark", "complaint", "diag", "proc", "guardian")
        )
    ] or [j for j, p in enumerate(profiles) if p == "text"] or [k - 1]

    repaired: list[list[str]] = []
    joiner = f"{delimiter} " if delimiter == "," else delimiter
    for row in body:
        if len(row) == k:
            repaired.append(row)
        elif len(row) < k:
            repaired.append(row + [""] * (k - len(row)))
        else:
            delta = len(row) - k
            best_row: list[str] | None = None
            best_score = -1e9
            for c in text_like_cols:
                if c + delta >= len(row):
                    continue
                cand = row[:c] + [joiner.join(row[c : c + delta + 1])] + row[c + delta + 1 :]
                if len(cand) != k:
                    continue
                score = sum(_cell_matches_profile(cand[j], profiles[j]) for j in range(k))
                if score > best_score:
                    best_score = score
                    best_row = cand
            if best_row is None:
                best_row = row[: k - 1] + [joiner.join(row[k - 1 :])]
            repaired.append(best_row)
    return repaired


def _classify_json_structure(data: Any) -> tuple[str, str | None]:
    """Return (doc_format, record_array_key)."""
    if not isinstance(data, dict):
        return "json_doc", None
    if data.get("resourceType") == "Bundle":
        return "fhir", None
    # If top-level already represents a single patient's report (e.g. {"patient": {...}, "panels": [...]})
    if isinstance(data.get("patient"), (dict, str)):
        return "json_doc", None

    # Check if there is a top-level list of record dicts
    candidate_keys: list[str] = []
    for k, v in data.items():
        if k in _SINGLE_DOC_ARRAY_KEYS:
            continue
        if isinstance(v, list) and v and all(isinstance(item, dict) for item in v):
            # Check if key name or item keys look like multi-record patient/visit/lab entries
            has_clue = (
                k.lower() in {"visits", "patients", "results", "records", "claims", "encounters", "admissions", "rows"}
                or any(
                    any(ik in _RECORD_ITEM_CLUE_KEYS or "name" in ik.lower() or "id" in ik.lower() for ik in item.keys())
                    for item in v[:5]
                )
            )
            if has_clue:
                candidate_keys.append(k)
    if len(candidate_keys) == 1:
        return "json_records", candidate_keys[0]
    return "json_doc", None


class IngestionEngine:
    """Deterministic chaos-resilient ingestion and quarantine gate."""

    def __init__(self, policy: dict[str, Any] | None = None) -> None:
        ing = (policy or {}).get("ingestion") or {}
        self.max_json_depth = int(ing.get("max_json_depth", 64))
        self.max_file_bytes = int(ing.get("max_file_bytes", 52_428_800))
        self.quarantine_corrupt = bool(ing.get("quarantine_corrupt_bytes", True))
        self.quarantine_mislabeled = bool(ing.get("quarantine_mislabeled_ext", True))

    def ingest_file(self, rel_path: str, full_path: Path) -> IngestedDocument:
        raw = full_path.read_bytes()
        f_sha = sha256_bytes(raw)
        ext = full_path.suffix.lower()

        if len(raw) > self.max_file_bytes:
            return IngestedDocument(rel_path, f_sha, "quarantined", "oversized_file")
        if ext in BINARY_EXTENSIONS or ext not in SUPPORTED_EXTENSIONS:
            return IngestedDocument(rel_path, f_sha, "quarantined", "unsupported_format")
        if not raw or not raw.strip():
            return IngestedDocument(rel_path, f_sha, "quarantined", "empty_file")

        bin_sig = _has_corrupt_binary_signatures(raw)
        if bin_sig is not None:
            return IngestedDocument(rel_path, f_sha, "quarantined", bin_sig)

        text, enc, dec_err = _decode_bytes(raw, quarantine_corrupt=self.quarantine_corrupt)
        if text is None or not text.strip():
            return IngestedDocument(rel_path, f_sha, "quarantined", dec_err or "empty_file")

        stripped = text.lstrip()

        if ext in (".csv", ".tsv"):
            if self.quarantine_mislabeled and stripped.startswith(("{", "[")):
                return IngestedDocument(rel_path, f_sha, "quarantined", "mislabeled_json_in_csv")
            if self.quarantine_mislabeled and stripped.startswith("<?xml"):
                return IngestedDocument(rel_path, f_sha, "quarantined", "mislabeled_xml_in_csv")
            delim = "\t" if ext == ".tsv" else ","
            try:
                rows = list(csv.reader(io.StringIO(text, newline=""), delimiter=delim))
            except csv.Error:
                return IngestedDocument(rel_path, f_sha, "quarantined", "malformed_csv")
            # Drop trailing completely empty newline rows if any, keeping header
            while rows and all(c == "" for c in rows[-1]):
                rows.pop()
            if not rows:
                return IngestedDocument(rel_path, f_sha, "quarantined", "empty_csv")
            header, body = rows[0], rows[1:]
            repaired_body = _realign_csv_rows(header, body, delim)
            return IngestedDocument(
                rel_path=rel_path,
                input_sha256=f_sha,
                status="ok",
                doc_format="tsv" if ext == ".tsv" else "csv",
                encoding=enc,
                delimiter=delim,
                raw_text=text,
                csv_header=header,
                csv_rows=repaired_body,
            )

        if ext == ".json":
            if not stripped.startswith(("{", "[")):
                return IngestedDocument(rel_path, f_sha, "quarantined", "malformed_json")
            if not _check_json_depth(text, self.max_json_depth):
                return IngestedDocument(rel_path, f_sha, "quarantined", "excessive_nesting")
            try:
                data = json.loads(text)
            except ValueError:
                return IngestedDocument(rel_path, f_sha, "quarantined", "malformed_json")
            jfmt, rec_key = _classify_json_structure(data)
            return IngestedDocument(
                rel_path=rel_path,
                input_sha256=f_sha,
                status="ok",
                doc_format=jfmt,
                encoding=enc,
                raw_text=text,
                json_data=data,
                json_record_key=rec_key,
            )

        if ext == ".jsonl":
            lines_data = []
            for ln in text.splitlines():
                if not ln.strip():
                    continue
                if not _check_json_depth(ln, self.max_json_depth):
                    return IngestedDocument(rel_path, f_sha, "quarantined", "excessive_nesting")
                try:
                    lines_data.append(json.loads(ln))
                except ValueError:
                    return IngestedDocument(rel_path, f_sha, "quarantined", "malformed_jsonl")
            return IngestedDocument(
                rel_path=rel_path,
                input_sha256=f_sha,
                status="ok",
                doc_format="jsonl",
                encoding=enc,
                raw_text=text,
                json_data=lines_data,
            )

        # Free-text (.txt, .log, .md)
        return IngestedDocument(
            rel_path=rel_path,
            input_sha256=f_sha,
            status="ok",
            doc_format="text",
            encoding=enc,
            raw_text=text,
        )
