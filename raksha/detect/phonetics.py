"""Pan-Indic numeral folding, Devanagari <-> Latin transliteration, and phonetic skeleton.

Designed to unify orthographically diverse Indian clinical mentions without memorization:
  - `Mohammad Shahid` == `Mohd. Shahid` == `Md Arif` == `मोहम्मद शाहिद`
  - `Hareesh Pandeya` == `Harish Pandey` == `Hareesh Pande` == `हरीश पांडे`
  - `Sukhwinder Kaur` == `Sukhvinder Kaur` == `सुखविंदर कौर`
  - `Brijesh Yadav` == `Brajesh Yadav` == `बृजेश यादव`
  - `Shanthi Choudhary` == `Shanti Chaudhary` == `शांति चौधरी`
  - `Fatma Bano` == `Fatima Bano` == `फ़ातिमा बानो`
  - `Amarganj Khurd` == `अमरगंज खुर्द`, `Durgamau Kalan` == `दुर्गामऊ कलां`
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

try:
    import jellyfish as _jellyfish
except ImportError:  # pragma: no cover
    _jellyfish = None

try:
    from rapidfuzz.distance import JaroWinkler as _JW
except ImportError:  # pragma: no cover
    _JW = None

try:
    from indic_transliteration import sanscript as _sanscript
except ImportError:  # pragma: no cover
    _sanscript = None

# Map Indic script digits (Devanagari, Bengali, Gurmukhi, Gujarati, Odia, Tamil, Telugu, Kannada, Malayalam) -> ASCII
_DIGIT_MAP: dict[int, str] = {}
for _base in (0x0966, 0x09E6, 0x0A66, 0x0AE6, 0x0B66, 0x0BE6, 0x0C66, 0x0CE6, 0x0D66):
    for _d in range(10):
        _DIGIT_MAP[_base + _d] = str(_d)

# Devanagari nukta normalization (e.g. क़ -> क, ज़ -> ज, फ़ -> फ)
_NUKTA_RE = re.compile("[\u093c\u200b\u200c\u200d\ufeff]")

# Standard Indian name prefix/title/honorific/kinship tokens (stripped from identity core)
TITLE_PREFIX_TOKENS = frozenset({
    "mr", "mrs", "ms", "miss", "smt", "shri", "sri", "shree", "kumari", "km",
    "late", "master", "baby", "mst", "b/o", "s/o", "d/o", "w/o", "f/o", "m/o",
    "श्री", "श्रीमती", "कुमारी", "स्व", "स्वर्गीय",
})

HONORIFIC_TOKENS = frozenset({
    "ji", "jee", "sahab", "saheb", "sab", "didi", "bhaiya", "bhai", "amma", "ammi",
    "abba", "papa", "mummy", "dada", "dadi", "nana", "nani", "kaka", "kaki",
    "baba", "babu", "chacha", "chachu", "chachi", "tau", "tai", "mama",
    "mami", "mausi", "bua", "behen", "behenji", "bahan", "beta", "beti", "uncle", "aunty",
    "जी", "साहब", "दीदी", "भैया", "अम्मा", "बाबू", "चाचा", "पापा", "मम्मी", "दादा", "दादी", "बहनजी",
})

# Generic Indian name tokens that carry low standalone identifying power (per SCORING.md)
GENERIC_NAME_TOKENS = frozenset({
    "kumar", "kumari", "devi", "bai", "lal", "ram", "singh", "kaur", "bano",
    "begum", "khatoon", "mohammad", "shaikh", "ali", "khan", "bibi", "prasad",
    "नाथ", "कुमार", "कुमारी", "देवी", "बाई", "सिंह", "कौर", "बानो", "खातून", "मोहम्मद",
})

# Canonical expansion of common Indian name abbreviations
_ABBREV_EXPANSIONS = {
    "md": "mohammad",
    "mohd": "mohammad",
    "muhd": "mohammad",
    "mohammed": "mohammad",
    "muhammad": "mohammad",
    "mahomed": "mohammad",
    "sk": "shaikh",
    "shk": "shaikh",
    "sheikh": "shaikh",
    "sekh": "shaikh",
    "kr": "kumar",
    "kmr": "kumar",
    "ch": "chaudhary",
}

# Fallback Devanagari consonant/vowel table in case sanscript outputs capitals/markers
_DEVA_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h", "ळ": "l",
}
_DEVA_VOWELS_INDEP = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ॲ": "a", "ऑ": "o",
}
_DEVA_MATRAS = {
    "ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo", "ृ": "ri",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॅ": "a", "ॉ": "o",
}
_HALANT = "्"
_NASALS = {"ं": "n", "ँ": "n", "ः": "h"}


def fold_indic_digits(text: str) -> str:
    """Translate any Indic digits to ASCII 0-9 while preserving exact string length (1-to-1 char map)."""
    return text.translate(_DIGIT_MAP)


def _deva_word_to_latin(word: str) -> str:
    """Schwa-aware Devanagari -> Latin transliterator tailored for Hindi/North-Indian names & places."""
    w = _NUKTA_RE.sub("", word)
    out: list[str] = []
    n = len(w)
    i = 0
    while i < n:
        ch = w[i]
        if ch in _DEVA_VOWELS_INDEP:
            out.append(_DEVA_VOWELS_INDEP[ch])
            i += 1
        elif ch in _DEVA_CONSONANTS:
            base = _DEVA_CONSONANTS[ch]
            nxt = w[i + 1] if i + 1 < n else ""
            if nxt == _HALANT:
                out.append(base)
                i += 2
            elif nxt in _DEVA_MATRAS:
                out.append(base + _DEVA_MATRAS[nxt])
                i += 2
            else:
                # Word-final schwa deletion in Hindi (unless single-consonant word or conjunct before it)
                is_word_end = (i == n - 1) or (i == n - 2 and nxt in _NASALS)
                prev_was_halant = i >= 2 and w[i - 1] == _HALANT
                if is_word_end and not prev_was_halant and n > 1:
                    out.append(base)
                else:
                    out.append(base + "a")
                i += 1
        elif ch in _DEVA_MATRAS:
            out.append(_DEVA_MATRAS[ch])
            i += 1
        elif ch in _NASALS:
            # Labial assimilation before p/b/m (e.g. अंबर -> ambar, पंप -> pamp)
            nxt_c = w[i + 1] if i + 1 < n else ""
            if ch == "ं" and nxt_c in ("प", "फ", "ब", "भ", "म"):
                out.append("m")
            elif ch == "ँ":
                pass  # chandrabindu vowel nasalization (कलां -> kalaa/kalan)
                if i == n - 1:
                    out.append("n")
            else:
                out.append(_NASALS[ch])
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


@lru_cache(maxsize=16384)
def transliterate_to_latin(text: str) -> str:
    """Convert Devanagari/mixed text into lowercase ASCII Latin."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFKC", fold_indic_digits(text))
    # Fast check if any Devanagari char exists
    if any("\u0900" <= c <= "\u097F" for c in norm):
        parts = re.split(r"([\u0900-\u097F]+)", norm)
        conv = [
            _deva_word_to_latin(p) if (p and "\u0900" <= p[0] <= "\u097F") else p
            for p in parts
        ]
        norm = "".join(conv)
    elif _sanscript is not None and any(ord(c) > 127 for c in norm):
        norm = unicodedata.normalize("NFKD", norm).encode("ascii", "ignore").decode("ascii")
    norm = unicodedata.normalize("NFKD", norm).encode("ascii", "ignore").decode("ascii")
    return norm.lower()


@lru_cache(maxsize=16384)
def indic_phonetic_code(token: str) -> str:
    """Map an Indian name/village token (any script) to a canonical phonetic skeleton."""
    lat = transliterate_to_latin(token).strip(" .,'\"-_()/\\")
    if not lat:
        return ""
    lat = _ABBREV_EXPANSIONS.get(lat, lat)

    # Orthogonal Indian phonological folding
    s = lat
    # Normalize common suffix variants: pandeya -> pande, choudhary -> chaudhari, etc.
    s = re.sub(r"(?:eya|ey|ay|ae)$", "e", s)
    s = re.sub(r"(?:iya|ia)$", "ia", s)
    s = re.sub(r"chh", "c", s)
    s = re.sub(r"ch", "c", s)
    s = re.sub(r"sh", "s", s)
    s = re.sub(r"ph", "f", s)
    s = re.sub(r"bh", "b", s)
    s = re.sub(r"gh", "g", s)
    s = re.sub(r"dh", "d", s)
    s = re.sub(r"th", "t", s)
    s = re.sub(r"kh", "k", s)
    s = re.sub(r"jh", "j", s)
    s = s.replace("w", "v").replace("z", "j").replace("q", "k").replace("x", "ks")
    s = re.sub(r"c(?=[eiy])", "s", s).replace("c", "k")

    # Long/diphthong vowel normalization
    s = (
        s.replace("ee", "i")
        .replace("oo", "u")
        .replace("ou", "u")
        .replace("au", "u")
        .replace("ow", "u")
        .replace("ai", "e")
        .replace("aa", "a")
    )
    # Brijesh / Brajesh / बृजेश equivalence: r + short vowel after initial consonant
    s = re.sub(r"^([bcdfgjklmnprstvk])r[ia]", r"\1r", s)

    # Collapse consecutive identical letters
    dedup: list[str] = []
    for ch in s:
        if ch.isalnum() and (not dedup or dedup[-1] != ch):
            dedup.append(ch)
    s = "".join(dedup)
    if len(s) <= 2:
        return s

    # Remove unstressed medial/final schwa 'a' while keeping initial vowel and distinctive i/u/e/o
    head, rest = s[0], s[1:]
    rest_no_a = rest.replace("a", "")
    # Also collapse i/u after consonants only mildly? Keep i/e/u/o so Salim != Salman, Asha != Usha!
    # Wait: Asha -> 'as', Usha -> 'us' (initial vowel kept!). Salim -> 'slm' vs Salman -> 'slmn' (n kept!).
    # Fatma ('ftm') == Fatima ('ftim') -> strip short unstressed 'i' between consonants when >=4 chars!
    skeleton = head + rest_no_a
    if len(skeleton) >= 4:
        skeleton = skeleton[0] + re.sub(r"(?<=[bcdfgjklmnprstvy])[iu](?=[bcdfgjklmnprstvy])", "", skeleton[1:])
    return skeleton


@lru_cache(maxsize=16384)
def canonicalize_name(raw_name: str) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Return (phonetic_all_tokens, phonetic_distinctive_tokens, initials) for a person name.

    Handles `Last, First` comma inversion, initials (`R. K. Sharma`), titles (`Smt.`, `Md.`),
    and Hinglish honorific suffixes (`Asha ji`, `Shahid sahab`, `Sunita amma`).
    """
    if not raw_name:
        return (), (), ()
    s = unicodedata.normalize("NFKC", raw_name).strip()
    # Handle "Surname, Firstname" inversion when comma separates 2 short name chunks
    if "," in s and not any(k in s.lower() for k in ("w/o", "s/o", "d/o", "c/o", "h.no", "ward", "vill")):
        parts_comma = [p.strip() for p in s.split(",") if p.strip()]
        if len(parts_comma) == 2 and all(len(p.split()) <= 2 for p in parts_comma):
            s = f"{parts_comma[1]} {parts_comma[0]}"

    lat = transliterate_to_latin(s)
    raw_tokens = [t for t in re.split(r"[^a-z0-9]+", lat) if t and not t.isdigit()]
    cleaned: list[str] = []
    for tok in raw_tokens:
        if tok in TITLE_PREFIX_TOKENS or tok in HONORIFIC_TOKENS:
            continue
        exp = _ABBREV_EXPANSIONS.get(tok, tok)
        if exp in TITLE_PREFIX_TOKENS or exp in HONORIFIC_TOKENS:
            continue
        cleaned.append(exp)

    all_phon: list[str] = []
    distinctive_phon: list[str] = []
    initials: list[str] = []
    generic_phon = {indic_phonetic_code(g) for g in GENERIC_NAME_TOKENS}

    for tok in cleaned:
        if len(tok) == 1:
            initials.append(tok)
            continue
        p = indic_phonetic_code(tok)
        if not p:
            continue
        all_phon.append(p)
        initials.append(tok[0])
        if tok not in GENERIC_NAME_TOKENS and p not in generic_phon:
            distinctive_phon.append(p)

    # If a name consists solely of generic tokens (e.g. "Mohan Kumar" -> mohan is distinctive; "Ram Kumar" -> keep all)
    if not distinctive_phon and all_phon:
        distinctive_phon = list(all_phon)

    return tuple(all_phon), tuple(distinctive_phon), tuple(initials)


def token_similarity(p1: str, p2: str) -> float:
    if not p1 or not p2:
        return 0.0
    if p1 == p2:
        return 1.0
    if _JW is not None:
        return float(_JW.normalized_similarity(p1, p2))
    if _jellyfish is not None:
        return float(_jellyfish.jaro_winkler_similarity(p1, p2))
    return 0.0


def names_compatible(name_a: str, name_b: str) -> tuple[bool, float]:
    """Check cross-script / fuzzy / single-token-vs-full-name compatibility.

    Returns `(is_compatible, similarity_score_in_0_1)`.
    """
    all_a, dist_a, _ = canonicalize_name(name_a)
    all_b, dist_b, _ = canonicalize_name(name_b)
    if not all_a or not all_b:
        return False, 0.0

    # Exact set match on distinctive tokens
    if set(dist_a) == set(dist_b) and len(dist_a) >= 1:
        # Check non-distinctive surname conflict if both have >=2 tokens
        if len(all_a) >= 2 and len(all_b) >= 2:
            # Ensure second/surname tokens are also compatible (e.g. Asha Rajput vs Asha Mishra -> False!)
            sur_a, sur_b = all_a[-1], all_b[-1]
            if sur_a != sur_b and token_similarity(sur_a, sur_b) < 0.86:
                # Allow only if one surname is Mohammad/prefix reorder (Mohammad Shahid vs Shahid Mohammad)
                if sorted(all_a) == sorted(all_b):
                    return True, 0.98
                return False, 0.2
        return True, 1.0 if len(all_a) == len(all_b) else 0.88

    # Reordered full name (e.g. Shahid Mohammad vs Mohammad Shahid)
    if sorted(all_a) == sorted(all_b):
        return True, 0.98

    # Single-name / fragmented note ("Asha" vs "Asha Rajput", "Shahid" vs "Mohammad Shahid")
    if len(dist_a) == 1 or len(dist_b) == 1:
        short = dist_a[0] if len(dist_a) == 1 else dist_b[0]
        pool = dist_b if len(dist_a) == 1 else dist_a
        best = max((token_similarity(short, cand) for cand in pool), default=0.0)
        if best >= 0.91:
            # Make sure if BOTH had 2+ tokens in all_a and all_b, their other tokens don't conflict!
            if len(all_a) >= 2 and len(all_b) >= 2:
                pair_sims = [
                    max(token_similarity(ta, tb) for tb in all_b) for ta in all_a
                ]
                if min(pair_sims) < 0.85:
                    return False, 0.2
            return True, 0.82 * best

    # General multi-token fuzzy alignment
    if len(all_a) == len(all_b):
        sims = [token_similarity(x, y) for x, y in zip(all_a, all_b)]
        avg = sum(sims) / len(sims)
        if min(sims) >= 0.86 and avg >= 0.90:
            return True, avg
        # Try reversed order
        if len(all_a) == 2:
            r_sims = [token_similarity(all_a[0], all_b[1]), token_similarity(all_a[1], all_b[0])]
            if min(r_sims) >= 0.88:
                return True, sum(r_sims) / 2.0

    return False, 0.0


@lru_cache(maxsize=8192)
def normalize_place_token(place: str) -> str:
    """Canonicalize Indian village/tehsil/district names across Latin & Devanagari."""
    if not place:
        return ""
    lat = transliterate_to_latin(place)
    toks = [t for t in re.split(r"[^a-z0-9]+", lat) if t and t not in ("vill", "village", "gram", "gaon", "tehsil", "distt", "district", "jila")]
    # Normalize kalan / khurd variants (kalaa / kalan -> kln, khurd -> krd)
    codes = []
    for t in toks:
        if t in ("kala", "kalaa", "kalan", "kalana", "kln"):
            codes.append("kln")
        elif t in ("khurd", "khurda", "kurd", "kurda", "krd"):
            codes.append("krd")
        else:
            codes.append(indic_phonetic_code(t))
    return " ".join(c for c in codes if c)
