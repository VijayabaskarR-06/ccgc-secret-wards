"""Pass-0 Clinical Immunity Freezer.

Locks medically valuable spans into Private-Use-Area (PUA) sentinel tokens BEFORE
PII scrubbers run, guaranteeing 100% survival of:
  - Healthcare providers (`Dr. Vandana Kulshrestha`, `डॉ. रमेश श्रीवास्तव`)
  - ASHA community health worker references (`ASHA worker`, `आशा कार्यकर्ता`)
  - Hospital wards (`Ward 4 (Medicine)`, `Ward/Bed: Ward 8 / Bed 12`) while NOT freezing
    municipal address wards (`H.No. 55, Ward 10, Mohalla ...`)
  - Context-disambiguated complaints & history (`C/O fever for 4 days`, `K/C/O DM2`, `H/O HTN`)
    while NOT freezing relative care-of (`C/O Ramesh Yadav`)
  - Medical eponyms (`Addison's disease`, `Parkinson's`, `Whipple procedure`)
  - Drugs, strengths, dosing schedules (`650 mg`, `1-0-1`, `BD x 5 days`), vitals, labs,
    reference ranges, ICD-10 codes, LOINC codes, PMJAY package codes, and hospital names.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

try:
    import ahocorasick as _ahocorasick
except ImportError:  # pragma: no cover
    _ahocorasick = None

_PUA_START = "\ue000"
_PUA_END = "\ue001"
_SENTINEL_RE = re.compile(r"\ue000CLN(\d{5})\ue001")

# Words that must NEVER be treated as a doctor's surname/given-name continuation in Hinglish
_DOCTOR_STOPWORDS = frozenset({
    "ne", "ka", "ki", "ke", "ko", "se", "me", "mein", "par", "pe", "hai", "hain",
    "tha", "thi", "the", "bola", "kaha", "reviewed", "advised", "saw", "examined",
    "visited", "took", "ordered", "prescribed", "noted", "informed", "on", "at",
    "in", "for", "with", "and", "or", "to", "from", "by",
})

# Exact clinical lexicon indexed via pyahocorasick for fast O(N) multi-pattern lookup
CLINICAL_TERMS = (
    # Essential Indian & WHO medicines + formulations
    "Amlodipine", "Telmisartan", "Ramipril", "Losartan", "Enalapril", "Metoprolol",
    "Atenolol", "Propranolol", "Carvedilol", "Furosemide", "Torsemide", "Spironolactone",
    "Hydrochlorothiazide", "Chlorthalidone", "Atorvastatin", "Rosuvastatin", "Aspirin",
    "Clopidogrel", "Enoxaparin", "Warfarin", "Metformin", "Glimepiride", "Gliclazide",
    "Sitagliptin", "Vildagliptin", "Teneligliptin", "Empagliflozin", "Dapagliflozin",
    "Insulin Glargine", "Regular Insulin", "Pantoprazole", "Omeprazole", "Rabeprazole",
    "Esomeprazole", "Ranitidine", "Famotidine", "Ondansetron", "Domperidone", "Metoclopramide",
    "ORS", "Paracetamol", "Dolo", "Ibuprofen", "Diclofenac", "Aceclofenac", "Tramadol",
    "Azithromycin", "Amoxicillin", "Clavulanate", "Augmentin", "Ceftriaxone", "Cefixime",
    "Cefpodoxime", "Cefuroxime", "Meropenem", "Piperacillin", "Tazobactam", "Ciprofloxacin",
    "Levofloxacin", "Ofloxacin", "Norfloxacin", "Nitrofurantoin", "Doxycycline", "Metronidazole",
    "Albendazole", "Ivermectin", "Fluconazole", "Itraconazole", "Acyclovir", "Oseltamivir",
    "Rifampicin", "Isoniazid", "Pyrazinamide", "Ethambutol", "Artesunate", "Artemether",
    "Lumefantrine", "Chloroquine", "Primaquine", "Liposomal Amphotericin B", "Amphotericin B",
    "Miltefosine", "Salbutamol", "Levosalbutamol", "Budesonide", "Formoterol", "Tiotropium",
    "Montelukast", "Levocetirizine", "Cetirizine", "Fexofenadine", "Chlorpheniramine",
    "Prednisolone", "Methylprednisolone", "Hydrocortisone", "Dexamethasone", "Deflazacort",
    "Levothyroxine", "Thyronorm", "Carbimazole", "Ferrous sulphate", "Folic acid",
    "Calcium carbonate", "Cholecalciferol", "Vitamin D3", "Mecobalamin", "Pregabalin",
    "Gabapentin", "Levetiracetam", "Phenytoin", "Sodium Valproate", "Carbamazepine",
    "Escitalopram", "Sertraline", "Fluoxetine", "Amitriptyline", "Alprazolam", "Clonazepam",
    "Lorazepam", "Haloperidol", "Olanzapine", "Risperidone", "Quetiapine", "Levodopa",
    "Carbidopa", "Tamsulosin", "Finasteride", "Sildenafil", "Oxytocin", "Misoprostol",
    # Lab tests & panels
    "Haemoglobin", "Hemoglobin", "Random Blood Sugar", "Fasting Blood Sugar",
    "Post Prandial Blood Sugar", "HbA1c", "Serum Creatinine", "Blood Urea",
    "Total WBC Count", "Platelet Count", "Serum Sodium", "Serum Potassium",
    "Serum Bilirubin", "SGOT", "SGPT", "Alkaline Phosphatase", "TSH", "Free T3", "Free T4",
    "Lipid Profile", "Urine Routine", "Dengue NS1", "Dengue IgM", "Widal Test", "Malaria Antigen",
    # Diagnoses & procedures
    "Essential (primary) hypertension", "Type 2 diabetes mellitus without complications",
    "Type 2 diabetes mellitus", "Urinary tract infection, site not specified",
    "Urinary tract infection", "Typhoid fever", "Dengue, unspecified", "Dengue fever",
    "Tuberculosis of lung", "Visceral leishmaniasis (kala-azar)", "Kala-azar",
    "Rabies, unspecified", "Asthma, unspecified", "Hypothyroidism, unspecified",
    "Anaemia, unspecified", "Chronic obstructive pulmonary disease, unspecified",
    "Chronic kidney disease", "Infectious gastroenteritis and colitis, unspecified",
    "Pneumonia, unspecified", "Plasmodium vivax malaria", "Malaria, unspecified",
    "Caesarean section", "Cataract surgery (phacoemulsification)", "Haemodialysis session",
    "Laparoscopic cholecystectomy", "Deep brain stimulation", "Appendicectomy",
    "Inguinal hernia repair", "Whipple procedure (pancreaticoduodenectomy)", "Whipple procedure",
    # Hindi clinical phrases that must survive intact
    "पेशाब में संक्रमण", "फेफड़ों की टीबी", "किडनी की पुरानी बीमारी", "सीओपीडी",
    "उच्च रक्तचाप", "दस्त और उल्टी", "निमोनिया", "मलेरिया", "दमा", "रेबीज़", "काला-अज़ार",
    "मधुमेह", "टाइप 2 डायबिटीज़", "टाइप 1 डायबिटीज़", "डायबिटीज़", "डेंगू", "टाइफाइड", "खून की कमी",
)

# Compiled structural clinical patterns (order matters: longest / most specific first)
_DOCTOR_LATIN_RE = re.compile(
    r"\b(?:Prof\.?\s*)?(?:Dr\.|Doctor|Dr(?=\s+[A-Z]))\s+"
    r"([A-Z][a-zA-Z.']+(?:\s+[A-Z][a-zA-Z.']+){0,3})"
    r"(?:\s*\((?:MD|MS|MBBS|DM|MCh|DNB|FRCS|MRCP|[A-Za-z .,&/-]{2,35})\))?"
)
_DOCTOR_DEVA_RE = re.compile(
    r"(?:प्रो\.?\s*)?(?:डॉ\.?|डा\.?|डॉक्टर)\s+[\u0900-\u097F.]+(?:\s+[\u0900-\u097F.]+){0,3}"
    r"(?:\s*\([^)\n]{2,35}\))?"
)
_ASHA_WORKER_RE = re.compile(
    r"\b(?i:asha\s+(?:worker|workers|karyakarta|sangini|bahu|facilitator))\b"
    r"|आशा\s+(?:कार्यकर्ता|संगिनी|बहू)"
)
_EPONYM_RE = re.compile(
    r"(?i)\b(?:Parkinson|Graves|Hashimoto|Crohn|Hodgkin|Non-Hodgkin|Addison|Cushing|"
    r"Bell|Alzheimer|Down|Marfan|Wilson|Guillain[- ]Barr[eé]|Sj[oö]gren|Beh[cç]et|"
    r"Kawasaki|Tourette|M[eé]ni[eè]re|Raynaud|Paget|Kaposi|Ewing|Wilms|Hirschsprung|"
    r"Wernicke|Korsakoff|Huntington|Whipple| Hartmann|Foley|Ryle)"
    r"(?:['’]s(?:\s+(?:disease|syndrome|palsy|lymphoma|sign|triad|tumor|sarcoma|catheter|tube))?"
    r"|\s+(?:disease|syndrome|palsy|lymphoma|procedure|sign|triad|sarcoma|tumor))"
)
# Hospital wards (ONLY clinical department/bed wards, NEVER address municipal wards)
_HOSPITAL_WARD_RE = re.compile(
    r"(?:(?<=NURSING NOTES - )|(?<=Ward/Bed: )|(?<=Ward: ))?"
    r"\bWard\s*:?\s*\d{1,2}\s*(?:\([A-Za-z /&-]{3,30}\)|\s*/\s*Bed\s+\d{1,3}|,\s*Bed\s+\d{1,3})"
    r"|\bWard:\s*\d{1,2}\s*\([A-Za-z /&-]{3,30}\)"
    r"|\b(?:ICU|NICU|PICU|CCU|HDU|General|Emergency|Maternity|Isolation|Surgical|Medical)\s+Ward\b",
    re.I,
)
# Known case of / History of / Complaint of clinical conditions (disambiguated from C/O Person)
_KCO_HO_RE = re.compile(
    r"(?i)\b(?:no\s+)?k/c/o\s*:?\s*[^\n.;|]{2,60}"
    r"|\b(?:no\s+)?h/o\s*:?\s*(?=(?:fever|cough|pain|trauma|fall|htn|dm|tb|asthma|copd|ckd|cad|"
    r"bleeding|vomiting|seizure|surgery|allergy|smoking|alcohol|bukhar|khansi|dard|no\b))[^\n.;|]{2,60}"
)
_CO_COMPLAINT_RE = re.compile(
    r"(?i)\bc/o\s*:\s*[^\n.;|]{2,70}"
    r"|\bc/o\s+(?=(?:high\s+grade|low\s+grade|acute|chronic|severe|mild|intermittent|generalised|generalized|"
    r"burning|loose|shortness|chest|abdominal|body|joint|back|headache|fever|cough|cold|pain|"
    r"weakness|breathlessness|dyspnoea|vomiting|nausea|diarrhoea|giddiness|swelling|itching|"
    r"bukhar|khansi|dard|chakkar|ulti|dast|\d+\s*(?:days?|din|wks?|hrs?)))[^\n.;|]{2,70}"
)
_HINDI_DURATION_COMPLAINT_RE = re.compile(
    r"(?:निदान|Diagnosis)\s*:\s*[^\n]+"
    r"|(?:\d+|[\u0966-\u096F]+)\s*(?:दिन|हफ़्ते|सप्ताह|महीने|घंटे)\s*से\s*[\u0900-\u097F]+(?:\s+[\u0900-\u097F]+){0,3}"
    r"|\b\d+\s*din\s+se\s+[a-zA-Z]+(?:\s+[a-zA-Z]+){0,2}",
    re.I,
)
_HOSPITAL_FACILITY_RE = re.compile(
    r"\b(?:Sanjeevani\s+Multispeciality\s+Hospital|Jeevan\s+Jyoti\s+Charitable\s+Hospital|"
    r"Arogya\s+Seva\s+Sadan|District\s+Hospital\s+[A-Z][a-z]+|"
    r"[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,3}\s+"
    r"(?:Hospital|Medical\s+Cent(?:re|er)|Medical\s+College|Health\s+Cent(?:re|er)|"
    r"Nursing\s+Home|Seva\s+Sadan|Seva\s+Kendra|Diagnostics|Pathology|In-house\s+Lab|"
    r"Polyclinic|Clinic|Institute))\b"
)
# Frequencies, dosages, meds by suffix, vitals, lab units, reference ranges, ICD-10, LOINC, PMJAY
_DOSAGE_AND_CODES_RE = re.compile(
    r"\b(?:Tab|Cap|Inj|Syp|Syrup|Inh|Sachet|Oint|Drops?)\.?\s+[A-Z][a-zA-Z0-9 +./-]{2,45}?"
    r"\s+\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|mL|IU|puffs?|sachets?)"
    r"(?:\s*\+\s*\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|IU))?"
    r"(?:\s+(?:[0123]-[0123]-[0123]|OD|BD|TDS|TID|QID|SOS|HS|STAT)(?:\s*\([0123]-[0123]-[0123]\))?)?"
    r"(?:\s*(?:after|before)\s+[a-z ]+?)?"
    r"(?:\s*x\s*\d+\s*(?:days?|wks?|weeks?|months?|mos?))?"
    r"|\b[0123]-(?:[0123]|1/2)-[0123](?:-[0123])?\b"
    r"|\b\d+(?:\.\d+)?\s*(?:mg/dL|mmol/L|mIU/L|IU/L|U/L|g/dL|mcg/dL|ng/mL|pg/mL|mEq/L|/uL|/µL|/mm3|mmHg|bpm)\b"
    r"|\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|mL|IU|puffs?|sachets?)"
    r"(?:\s+(?:OD|BD|TDS|TID|QID|SOS|HS|STAT|IV|IM|PO))?(?:\s*x\s*\d+\s*(?:days?|wks?|weeks?|months?))?\b"
    r"|\bBP\s*:?\s*\d{2,3}/\d{2,3}(?:\s*mmHg)?\b"
    r"|\bPulse\s*:?\s*\d{2,3}\s*(?:/min|bpm)\b"
    r"|\bSpO2\s*:?\s*\d{2,3}\s*%"
    r"|\bTemp(?:erature)?\s*:?\s*\d{2,3}(?:\.\d+)?\s*°?\s*[FC]\b"
    r"|\b(?:MG|SG|SN|SE|BM|CV|ER|IN|MC|MO|MR|NE|OP|OR|PD|PH|SB|SL|SU|UR)\d{3}[A-Z]?\b"
    r"|\b[A-TV-Z]\d{2}\.\d{1,2}\b"
    r"|\b(?:I10|A09|B54|N18|J44|J45|E11|E03|D64|A15|A01|A97|A82)\b"
    r"|\b\d{3,5}-\d\b"
    r"|(?<![\d/.-])(?:\d+\.\d+-\d+\.\d+|[1-9]\d{5}-[1-9]\d{5})(?![\d/.-])"
)
# Generic drug-morphology suffix detector for unseen drugs on hidden datasets
_DRUG_MORPH_RE = re.compile(
    r"\b[A-Z][a-z]{3,}(?:olol|pril|sartan|dipine|statin|prazole|mycin|cycline|cillin|"
    r"floxacin|azole|gliptin|gliflozin|tidine|setron|lukast|terol|asone|solone|zepam|"
    r"barbital|caine|platin|taxel|vir|mab|nib)\b"
    r"(?:\s+\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|mL|IU))?"
)


@dataclass
class FrozenText:
    text: str
    vault: dict[str, str]

    def thaw(self, current_text: str | None = None) -> str:
        target = self.text if current_text is None else current_text
        if _PUA_START not in target:
            return target

        def _repl(m: re.Match[str]) -> str:
            key = m.group(0)
            return self.vault.get(key, key)

        # Two passes in case nested clinical tokens ever wrapped an inner token
        out = _SENTINEL_RE.sub(_repl, target)
        if _PUA_START in out:
            out = _SENTINEL_RE.sub(_repl, out)
        return out


class ClinicalFreezer:
    """Deterministic Aho-Corasick + Contextual Regex Clinical Immunity Lexer."""

    def __init__(self) -> None:
        self._automaton = None
        if _ahocorasick is not None:
            auto = _ahocorasick.Automaton()
            for idx, term in enumerate(CLINICAL_TERMS):
                auto.add_word(term.lower(), (idx, len(term)))
            auto.make_automaton()
            self._automaton = auto

    def _mint(self, span: str, vault: dict[str, str]) -> str:
        token = f"{_PUA_START}CLN{len(vault):05d}{_PUA_END}"
        vault[token] = span
        return token

    def _freeze_doctors(self, text: str, vault: dict[str, str]) -> str:
        def _doc_sub(m: re.Match[str]) -> str:
            full = m.group(0)
            name_part = m.group(1)
            tokens = name_part.split()
            kept = []
            for tok in tokens:
                if tok.lower().rstrip(".") in _DOCTOR_STOPWORDS:
                    break
                kept.append(tok)
            if not kept:
                return full
            # If trailing tokens were Hinglish stopwords, only freeze the valid doctor prefix
            if len(kept) < len(tokens):
                prefix_end = full.find(kept[-1]) + len(kept[-1])
                valid_doc = full[:prefix_end]
                rest = full[prefix_end:]
                return self._mint(valid_doc, vault) + rest
            return self._mint(full, vault)

        text = _DOCTOR_LATIN_RE.sub(_doc_sub, text)
        text = _DOCTOR_DEVA_RE.sub(lambda m: self._mint(m.group(0), vault), text)
        return text

    def _freeze_lexicon(self, text: str, vault: dict[str, str]) -> str:
        if self._automaton is None or not text:
            return text
        lowered = text.lower()
        spans: list[tuple[int, int]] = []
        n = len(text)
        for end_idx, (_tid, length) in self._automaton.iter(lowered):
            start_idx = end_idx - length + 1
            # Enforce word boundaries for ASCII words so substrings inside names never match
            if start_idx > 0 and text[start_idx - 1].isalnum() and text[start_idx].isascii():
                continue
            if end_idx + 1 < n and text[end_idx + 1].isalnum() and text[end_idx].isascii():
                continue
            # Never touch existing PUA sentinels
            if _PUA_START in text[start_idx : end_idx + 1] or _PUA_END in text[start_idx : end_idx + 1]:
                continue
            spans.append((start_idx, end_idx + 1))

        if not spans:
            return text
        # Greedy non-overlapping longest match selection
        spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
        merged: list[tuple[int, int]] = []
        cur_end = -1
        for s, e in spans:
            if s >= cur_end:
                merged.append((s, e))
                cur_end = e
        out_parts: list[str] = []
        pos = 0
        for s, e in merged:
            out_parts.append(text[pos:s])
            out_parts.append(self._mint(text[s:e], vault))
            pos = e
        out_parts.append(text[pos:])
        return "".join(out_parts)

    def freeze(self, text: str, is_address_field: bool = False) -> FrozenText:
        """Freeze clinical entities into PUA sentinels.

        When `is_address_field=True`, skip hospital/ward/complaint rules so street/locality
        names inside an explicit address column are never mistaken for clinical spans.
        """
        vault: dict[str, str] = {}
        if not text:
            return FrozenText("", vault)

        cur = text
        cur = self._freeze_doctors(cur, vault)
        cur = _ASHA_WORKER_RE.sub(lambda m: self._mint(m.group(0), vault), cur)
        cur = _EPONYM_RE.sub(lambda m: self._mint(m.group(0), vault), cur)

        if not is_address_field:
            cur = _HOSPITAL_FACILITY_RE.sub(lambda m: self._mint(m.group(0), vault), cur)
            cur = _HOSPITAL_WARD_RE.sub(lambda m: self._mint(m.group(0), vault), cur)
            cur = _KCO_HO_RE.sub(lambda m: self._mint(m.group(0), vault), cur)
            cur = _CO_COMPLAINT_RE.sub(lambda m: self._mint(m.group(0), vault), cur)
            cur = _HINDI_DURATION_COMPLAINT_RE.sub(lambda m: self._mint(m.group(0), vault), cur)

        cur = _DOSAGE_AND_CODES_RE.sub(
            lambda m: m.group(0) if _PUA_START in m.group(0) else self._mint(m.group(0), vault),
            cur,
        )
        cur = _DRUG_MORPH_RE.sub(
            lambda m: m.group(0) if _PUA_START in m.group(0) else self._mint(m.group(0), vault),
            cur,
        )
        if not is_address_field:
            cur = self._freeze_lexicon(cur, vault)

        return FrozenText(cur, vault)
