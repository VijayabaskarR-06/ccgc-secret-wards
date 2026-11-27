#!/usr/bin/env python3
"""Offline, deterministic training script for CCGC's Orthographic Tri-Script CRF.

Generates synthetic clinical, nursing, helpdesk, ambulance, visitor-log, WhatsApp, and
prescription sentences in English, Hindi (Devanagari), and Hinglish using `Faker(['en_IN', 'hi_IN'])`
and trains a lightweight (< 1 MB) `sklearn-crfsuite` L-BFGS + ElasticNet linear-chain CRF.

Zero real data and zero `dev/` files are read by this script.
"""
from __future__ import annotations

import pickle
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import sklearn_crfsuite
from faker import Faker

from raksha.detect.crf_tagger import extract_sentence_features, tokenize_with_spans


def _bio_tag_template(text: str, per_spans: list[str], rel_spans: list[str]) -> tuple[list[str], list[str]]:
    tok_spans = tokenize_with_spans(text)
    toks = [t for t, _, _ in tok_spans]
    labels = ["O"] * len(toks)

    def _mark(target: str, prefix: str) -> None:
        if not target:
            return
        start = 0
        while True:
            idx = text.find(target, start)
            if idx < 0:
                break
            end = idx + len(target)
            first = True
            for ti, (_, ts, te) in enumerate(tok_spans):
                if ts >= idx and te <= end and labels[ti] == "O":
                    labels[ti] = f"B-{prefix}" if first else f"I-{prefix}"
                    first = False
            start = end

    for r in sorted(rel_spans, key=len, reverse=True):
        _mark(r, "REL")
    for p in sorted(per_spans, key=len, reverse=True):
        _mark(p, "PER")
    return toks, labels


def build_synthetic_corpus(seed: int = 20261126, n_samples: int = 2800) -> tuple[list[list[dict]], list[list[str]]]:
    rng = random.Random(seed)
    fake_en = Faker("en_IN")
    fake_hi = Faker("hi_IN")
    Faker.seed(seed)

    # Regional pan-Indian synthetic name pools to diversify orthographic suffixes beyond Faker defaults
    extra_first_en = [
        "Zorawar", "Tsering", "Ilavenil", "Kaveri", "Sukhwinder", "Jaspreet", "Shabana",
        "Zainab", "Rukhsana", "Brijesh", "Hareesh", "Kamla", "Parvati", "Usha", "Salma",
        "Muthu", "Lakshmi", "Subhash", "Tenzin", "Pema", "Bikram", "Debashish", "Ananya",
        "Farida", "Irfan", "Zubair", "Naseem", "Javed", "Kuldeep", "Harpreet",
    ]
    extra_last_en = [
        "Qadri", "Wangmo", "Bhattacharya", "Nambiar", "Siddiqui", "Qureshi", "Ansari",
        "Nishad", "Paswan", "Kushwaha", "Prajapati", "Lodhi", "Chaudhary", "Chauhan",
        "Pandeya", "Masih", "Baig", "Kaur", "Thakur", "Pillai", "Chatterjee", "Dorjee",
    ]
    extra_first_hi = [
        "मोहम्मद", "पार्वती", "सुनीता", "कमला", "रीना", "गीता", "हरीश", "मनोज", "सुनील",
        "नरेश", "इरफ़ान", "सलमा", "कविता", "सुखविंदर", "रुख़साना", "फ़ातिमा", "अनीता",
    ]
    extra_last_hi = [
        "शाहिद", "पांडे", "पटेल", "निषाद", "चौहान", "ठाकुर", "यादव", "मिश्रा", "चौधरी",
        "मलिक", "अंसारी", "कौर", "सिद्दीक़ी", "क़ुरैशी", "शर्मा", "तिवारी", "वर्मा",
    ]
    honorifics = ["ji", "sahab", "didi", "amma", "bhaiya", "babu", "chachu"]
    frozen_tok = "\ue000CLN00001\ue001"

    X, Y = [], []

    for _ in range(n_samples):
        f_en = rng.choice(extra_first_en) if rng.random() < 0.45 else fake_en.first_name()
        l_en = rng.choice(extra_last_en) if rng.random() < 0.45 else fake_en.last_name()
        rf_en = rng.choice(extra_first_en) if rng.random() < 0.4 else fake_en.first_name()
        rl_en = rng.choice(extra_last_en) if rng.random() < 0.4 else fake_en.last_name()

        full_en = f"{f_en} {l_en}"
        rel_en = f"{rf_en} {rl_en}" if rng.random() < 0.75 else rf_en
        f_hi = rng.choice(extra_first_hi) if rng.random() < 0.5 else fake_hi.first_name()
        l_hi = rng.choice(extra_last_hi) if rng.random() < 0.5 else fake_hi.last_name()
        rf_hi = rng.choice(extra_first_hi)
        rl_hi = rng.choice(extra_last_hi)
        full_hi = f"{f_hi} {l_hi}"
        rel_hi = f"{rf_hi} {rl_hi}"
        phone = f"{rng.choice('6789')}{rng.randint(100000000, 999999999)}"
        hon = rng.choice(honorifics)
        rel_tag = rng.choice(["S/o", "W/o", "D/o", "C/O"])

        kind = rng.randrange(18)
        per_list: list[str] = []
        rel_list: list[str] = []

        if kind == 0:
            sent = f"Patient Name: {full_en}   Age/Sex: {rng.randint(5, 92)} Yrs/F"
            per_list = [full_en]
        elif kind == 1:
            sent = f"Name: {full_en.upper()}   Age: {rng.randint(18, 88)}/M   Reg No: JJH-0076900"
            per_list = [full_en.upper()]
        elif kind == 2:
            sent = f"{rel_tag} {rel_en}"
            rel_list = [rel_en]
        elif kind == 3:
            sent = f"15/04/2026 22:00 - {f_en} {hon} ka {frozen_tok}, pulse 98. Bukhar 101 F."
            per_list = [f_en]
        elif kind == 4:
            sent = f"14:00 - {full_en} - {frozen_tok}. Attendant ({rel_tag} {rel_en}) informed about diet."
            per_list = [full_en]
            rel_list = [rel_en]
        elif kind == 5:
            sent = f"{f_en} ka {frozen_tok}, khana kam kha rahe hain. Review after 2 weeks."
            per_list = [f_en]
        elif kind == 6:
            sent = f"Treated conservatively. {f_en} {hon} ki condition ab stable hai."
            per_list = [f_en]
        elif kind == 7:
            sent = f"[23/06/26, 8:11 pm] {rf_en} {hon.title()}: <attachment: report.pdf>"
            rel_list = [rf_en]
        elif kind == 8:
            sent = f"Report of {f_en} {hon}  {rng.randint(20, 75)} Y / F"
            per_list = [f_en]
        elif kind == 9:
            sent = f"{f_en}, {rel_tag} {rf_en}, discharged in stable condition."
            per_list = [f_en]
            rel_list = [rf_en]
        elif kind == 10:
            sent = f"called by {full_en} {phone[:5]}-{phone[5:]}"
            per_list = [full_en]
        elif kind == 11:
            sent = f"Consent witnessed by {full_en}, phone {phone}."
            per_list = [full_en]
        elif kind == 12:
            sent = f"18:40 - {full_en} (attendant, bed {rng.randint(1, 30)}), mob {phone}"
            per_list = [full_en]
        elif kind == 13:
            sent = f"Sample received from {f_en}'s attendant ({rel_tag} {rel_en})."
            per_list = [f_en]
            rel_list = [rel_en]
        elif kind == 14:
            sent = f"मरीज़ का नाम: {full_hi}    आयु: {rng.randint(10, 85)} वर्ष / महिला"
            per_list = [full_hi]
        elif kind == 15:
            sent = f"{rng.choice(['पति', 'पिता'])} का नाम: {rel_hi}"
            rel_list = [rel_hi]
        elif kind == 16:
            sent = f"{full_hi} को {frozen_tok} है। नाम: {full_hi}"
            per_list = [full_hi]
        else:
            # Pure negative clinical / protocol / clean sentence (prevent false positives!)
            neg_templates = [
                f"Presenting complaints: {frozen_tok}, generalised weakness.",
                f"Advice: Low salt, diabetic diet. Review in OPD after 2 weeks with {frozen_tok}.",
                f"Medications on discharge: 1. {frozen_tok} x 15 days",
                "Export bundle prepared by the hospital IT cell for the research data request.",
                f"Next morning 06:00 - Patient ne raat theek se neend li. RBS {frozen_tok}.",
                f"Treated for {frozen_tok}. Continue {frozen_tok}.",
                "oxygen given en route",
                f"Dr ne bola {frozen_tok} lena hai",
            ]
            sent = rng.choice(neg_templates)

        toks, labels = _bio_tag_template(sent, per_list, rel_list)
        X.append(extract_sentence_features(toks))
        Y.append(labels)

    return X, Y


def main() -> int:
    out_dir = ROOT / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "hinglish_ner.crfsuite.pkl"

    X, Y = build_synthetic_corpus()
    crf = sklearn_crfsuite.CRF(
        algorithm="lbfgs",
        c1=0.15,
        c2=0.10,
        max_iterations=120,
        all_possible_transitions=True,
    )
    crf.fit(X, Y)

    with out_path.open("wb") as f:
        pickle.dump(crf, f, protocol=pickle.HIGHEST_PROTOCOL)

    n_states = len(crf.state_features_)
    n_trans = len(crf.transition_features_)
    size_kb = out_path.stat().st_size / 1024.0
    print(
        f"Trained HinglishCRFTagger: {out_path.relative_to(ROOT)} | "
        f"size={size_kb:.1f} KB | state_weights={n_states} | transition_weights={n_trans} | "
        f"total_parameters={n_states + n_trans}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
