"""Lightweight (< 2 MB) Linear-Chain CRF sequence tagger for unseen names in English, Hindi, and Hinglish.

Uses ONLY orthographic, script-transition, character affix, punctuation, clinical-sentinel,
and +/-3 contextual trigger features (zero raw-word memorization of patient names) so it
generalizes to unseen regional names and planted canary identities.
"""
from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Any

_TOKEN_RE = re.compile(
    r"\ue000CLN\d{5}\ue001"
    r"|[\u0900-\u097F]+(?:\u093c[\u0900-\u097F]*)*"
    r"|[A-Za-z]+(?:'[A-Za-z]+)?"
    r"|\d+"
    r"|[^\sA-Za-z0-9\u0900-\u097F]"
)

# Contextual cue categories (structural/grammatical cues, NOT patient names)
_ROLE_LEFT_CUES = frozenset({
    "name", "naam", "patient", "pt", "marij", "rogi", "attendant", "visitor", "guardian",
    "relative", "father", "mother", "husband", "wife", "son", "daughter", "spouse",
    "caller", "witness", "witnessed", "called", "raised", "reported", "accompanied",
    "brought", "informant", "contact", "care", "by", "of", "for", "from",
    "नाम", "मरीज़", "रोगी", "पति", "पिता", "माता", "पुत्र", "पुत्री", "पत्नी", "द्वारा",
})
_REL_MARKERS = frozenset({"s", "d", "w", "h", "f", "m", "c", "g"})
_HINGLISH_POST = frozenset({
    "ji", "jee", "sahab", "saheb", "didi", "bhaiya", "bhai", "amma", "ammi", "babu",
    "chacha", "chachu", "ka", "ki", "ke", "ko", "ne", "जी", "साहब", "दीदी", "को", "का", "की", "के",
})
_CLINICAL_WORDS = frozenset({
    "hospital", "multispeciality", "charitable", "sadan", "clinic", "pathology", "diagnostics",
    "medical", "centre", "center", "health", "nursing", "home", "institute", "memorial", "general",
    "lab", "ward", "bed", "medicine", "surgery", "opd", "ipd", "discharge", "summary",
    "prescription", "rx", "report", "notes", "nursing", "visitor", "log", "visit",
    "date", "age", "sex", "gender", "mob", "mobile", "phone", "address", "vill",
    "village", "tehsil", "distt", "district", "advice", "review", "low", "salt",
    "diabetic", "diet", "stable", "condition", "discharged", "treated", "admitted",
    "course", "presenting", "complaints", "history", "diagnosis", "medications",
    "continue", "forwarded", "call", "karo", "problem", "bola", "lena", "hai", "hain",
    "डिस्चार्ज", "सारांश", "पर्चा", "ओपीडी", "आयु", "वर्ष", "महिला", "पुरुष", "पता",
    "ग्राम", "तहसील", "जिला", "मोबाइल", "भर्ती", "छुट्टी", "तारीख", "निदान", "बुखार", "दिन",
})


def word_shape(tok: str) -> str:
    if tok.startswith("\ue000CLN"):
        return "<CLINICAL_FROZEN>"
    out: list[str] = []
    for ch in tok:
        if "\u0900" <= ch <= "\u097F":
            sc = "D"
        elif "A" <= ch <= "Z":
            sc = "X"
        elif "a" <= ch <= "z":
            sc = "x"
        elif ch.isdigit():
            sc = "d"
        else:
            sc = ch
        if not out or out[-1] != sc:
            out.append(sc)
    return "".join(out)[:8]


def script_class(tok: str) -> str:
    if tok.startswith("\ue000CLN"):
        return "FROZEN"
    if any("\u0900" <= c <= "\u097F" for c in tok):
        return "DEVA"
    if tok.isalpha():
        return "LATIN"
    if tok.isdigit():
        return "DIGIT"
    return "PUNCT"


def tokenize_with_spans(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]


def _single_tok_props(tok: str) -> dict[str, Any]:
    low = tok.lower()
    sc = script_class(tok)
    is_frozen = sc == "FROZEN"
    return {
        "shape": word_shape(tok),
        "script": sc,
        "len": min(len(tok), 12) if not is_frozen else 0,
        "is_title": tok.istitle() if sc == "LATIN" else False,
        "is_upper": tok.isupper() if sc == "LATIN" else False,
        "is_frozen": is_frozen,
        "is_phone_len": sc == "DIGIT" and len(tok) in (5, 10, 11, 12),
        "is_role_cue": low in _ROLE_LEFT_CUES,
        "is_hinglish_post": low in _HINGLISH_POST,
        "is_clinical_hdr": low in _CLINICAL_WORDS,
        "suf2": low[-2:] if (not is_frozen and len(low) >= 3 and sc in ("LATIN", "DEVA")) else "",
        "suf3": low[-3:] if (not is_frozen and len(low) >= 4 and sc in ("LATIN", "DEVA")) else "",
        "pre2": low[:2] if (not is_frozen and len(low) >= 3 and sc in ("LATIN", "DEVA")) else "",
    }


def extract_sentence_features(tokens: list[str]) -> list[dict[str, Any]]:
    """Extract purely structural/orthographic/contextual features (NO raw name memorization)."""
    props = [_single_tok_props(t) for t in tokens]
    lows = [t.lower() for t in tokens]
    n = len(tokens)
    feats_list: list[dict[str, Any]] = []

    for i in range(n):
        p = props[i]
        f: dict[str, Any] = {
            "bias": 1.0,
            "shape": p["shape"],
            "script": p["script"],
            "len": p["len"],
            "is_title": p["is_title"],
            "is_upper": p["is_upper"],
            "is_frozen": p["is_frozen"],
            "is_role_cue": p["is_role_cue"],
            "is_hinglish_post": p["is_hinglish_post"],
            "is_clinical_hdr": p["is_clinical_hdr"],
            "suf2": p["suf2"],
            "suf3": p["suf3"],
            "pre2": p["pre2"],
            "BOS": i == 0,
            "EOS": i == n - 1,
        }
        # Check S/o, W/o, D/o, C/O pattern immediately to the left (e.g. W / o <Name>)
        if i >= 3 and lows[i - 3] in _REL_MARKERS and lows[i - 2] == "/" and lows[i - 1] == "o":
            f["after_rel_slash"] = True
        if i >= 4 and lows[i - 4] in _REL_MARKERS and lows[i - 3] == "/" and lows[i - 2] == "o":
            f["after_rel_slash_2"] = True

        for offset in (-3, -2, -1, 1, 2, 3):
            j = i + offset
            if 0 <= j < n:
                pj = props[j]
                tag = f"{offset:+d}"
                f[f"{tag}:shape"] = pj["shape"]
                f[f"{tag}:script"] = pj["script"]
                f[f"{tag}:role"] = pj["is_role_cue"]
                f[f"{tag}:post"] = pj["is_hinglish_post"]
                f[f"{tag}:clin"] = pj["is_clinical_hdr"]
                f[f"{tag}:phone"] = pj["is_phone_len"]
                f[f"{tag}:frozen"] = pj["is_frozen"]
                # Keep ONLY grammatical function/cue tokens in context, never open-vocabulary names
                if pj["is_role_cue"] or pj["is_hinglish_post"] or pj["script"] == "PUNCT":
                    f[f"{tag}:cue_tok"] = lows[j]
        feats_list.append(f)
    return feats_list


class HinglishCRFTagger:
    """Wrapper around trained `sklearn-crfsuite` linear-chain CRF."""

    def __init__(self, model_path: Path | None = None) -> None:
        if model_path is None:
            model_path = Path(__file__).resolve().parents[2] / "models" / "hinglish_ner.crfsuite.pkl"
        self.model_path = model_path
        self._crf = None
        if self.model_path.is_file():
            with self.model_path.open("rb") as f:
                self._crf = pickle.load(f)

    @property
    def available(self) -> bool:
        return self._crf is not None

    def predict_person_spans(self, frozen_text: str) -> list[tuple[int, int, str]]:
        """Return `(start, end, entity_type)` for PERSON/RELATIVE spans predicted in `frozen_text`."""
        if self._crf is None or not frozen_text.strip():
            return []
        spans_out: list[tuple[int, int, str]] = []
        cursor = 0
        for line in frozen_text.splitlines(keepends=True):
            tok_spans = tokenize_with_spans(line)
            if tok_spans:
                toks = [t for t, _, _ in tok_spans]
                feats = extract_sentence_features(toks)
                labels = self._crf.predict_single(feats)
                i = 0
                while i < len(labels):
                    lbl = labels[i]
                    if lbl.startswith(("B-PER", "I-PER", "B-REL", "I-REL")) and not toks[i].startswith("\ue000CLN"):
                        etype = "RELATIVE_NAME" if "REL" in lbl else "PATIENT_NAME"
                        s_char = cursor + tok_spans[i][1]
                        e_char = cursor + tok_spans[i][2]
                        j = i + 1
                        while j < len(labels) and labels[j] in (f"I-{'REL' if etype == 'RELATIVE_NAME' else 'PER'}",):
                            if toks[j].startswith("\ue000CLN"):
                                break
                            e_char = cursor + tok_spans[j][2]
                            j += 1
                        surface = frozen_text[s_char:e_char].strip()
                        if len(surface) >= 3 and surface.lower() not in _CLINICAL_WORDS:
                            spans_out.append((s_char, e_char, etype))
                        i = j
                    else:
                        i += 1
            cursor += len(line)
        return spans_out
