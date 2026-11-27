# CCGC: Counterfactual Clinical Graph Compiler (`ccgc-secret-wards`)

> **Scalar Yugaantar Hackathon · Track 3: "Secret Wards"**  
> Offline, 2-CPU deterministic, zero-LLM clinical privacy firewall, cross-script record linker, and counterfactual voter-list re-identification shield for heterogeneous Indian hospital exports.

---

## 1. Quick Start & Reproducible Execution

### Setup (runs once; installs wheel-backed CPU dependencies)
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### Offline Sanitization Run (`RAKSHA_SECRET` required via environment; zero network access)
```bash
RAKSHA_SECRET="your-release-secret" .venv/bin/python main.py \
  --input /path/to/raw_hospital_dump \
  --output /path/to/release_output
```

### Optional: Re-train the Classical Linear-Chain CRF from Scratch (100% synthetic, offline)
```bash
.venv/bin/python scripts/train_crf.py
```

### Repository Layout
```text
.
├── raksha.toml                  # Official submission contract manifest
├── requirements.txt             # Pinned CPU-only wheel-backed Python libraries (zero LLMs)
├── main.py                      # Line-1 zero-leak security lockdown & 5-pass CCGC orchestrator
├── config/
│   └── policy.yaml              # Declarative privacy, linkage, and ingestion thresholds
├── models/
│   └── hinglish_ner.crfsuite.pkl # Declared 65.2 KB linear-chain CRF (423 total parameters)
├── scripts/
│   └── train_crf.py             # Reproducible synthetic CRF training script (Faker en_IN/hi_IN)
├── docs/
│   └── PROJECT_BRIEF.md         # 2-Page Project Brief (architecture, USP & trade-offs)
└── raksha/
    ├── security/vault.py        # HKDF-SHA256 subkey ring, zero-leak excepthook/logger, AES-256-GCM vault
    ├── ingest/reader.py         # Encoding recovery, iterative JSON depth gate, shifted-CSV realigner
    ├── ingest/extractor.py      # Pass-1 multi-format RecordExtraction signature unroller
    ├── clinical/freezer.py      # Pass-0 Aho-Corasick + contextual regex Clinical Immunity Freezer
    ├── detect/phonetics.py      # Pan-Indic numeral folding, Devanagari transliterator, phonetic skeleton
    ├── detect/crf_tagger.py     # Orthographic & +/-3 contextual CRF wrapper
    ├── detect/sieve.py          # Tri-Script PII sieve, hidden-channel scanner, date-order inference
    ├── linkage/linker.py        # Two-stage veto-gated Fellegi-Sunter graph linker
    ├── privacy/shield.py        # Counterfactual voter-attacker simulator & adaptive quasi-ID shield
    └── emit/writer.py           # UTF-8 CSV/TSV, JSON, and structural HL7 FHIR R4 transactional emitter
```

---

## 2. System Architecture (5-Pass Counterfactual Clinical Graph Compiler)

```text
                       Read-Only Input Tree ({input}) + RAKSHA_SECRET (env)
                                                │
       ┌────────────────────────────────────────┴────────────────────────────────────────┐
       ▼                                                                                 ▼
┌─────────────────────────────────────────┐                                ┌───────────────────────────┐
│ PASS 0: Chaos Ingestion & Quarantine    │                                │ HKDF-SHA256 KeyRing       │
│ • Raw byte SHA-256 commitment           │─── Corrupt / PDF / JPG / XML ─▶│ • subkey_pseudonym        │
│ • UTF-8 / BOM / UTF-16 / cp1252 decode  │    >64-deep / Truncated JSON   │ • subkey_dateshift        │
│ • Mislabeled ext & mid-stream byte gate │    Mislabeled CSV -> Quarantine│ • subkey_filename         │
│ • Shifted-CSV column-profile realigner  │                                │ • subkey_fhir_uuid        │
└───────────────────┬─────────────────────┘                                └─────────────┬─────────────┘
                    │                                                                    │
                    ▼                                                                    │
┌──────────────────────────────────────────────────────────────────────────┐             │
│ PASS 0.5: Clinical Immunity Freezer (Freeze-First PUA Sentinel Lexer)    │             │
│ • Locks `Dr. <Name>`, `ASHA worker`, hospital `Ward N (Dept)`, eponyms   │             │
│   (`Addison's`, `Parkinson's`, `Whipple`), `C/O <symptom>`, `K/C/O`,     │             │
│   `H/O`, drugs, strengths (`650 mg`), schedules (`1-0-1`), vitals, labs, │             │
│   reference ranges, ICD-10, LOINC, PMJAY codes into `\uE000CLN...\uE001` │             │
└───────────────────┬──────────────────────────────────────────────────────┘             │
                    ▼                                                                    │
┌──────────────────────────────────────────────────────────────────────────┐             │
│ PASS 1A: Tri-Script PII Sieve & Signature Extractor                      │             │
│ • Header + value-distribution semantic column/key classifier             │             │
│ • Indic numeral folding + precision regexes (Aadhaar + Verhoeff/context, │             │
│   ABHA, PAN, PMJAY/Policy, MRN/UHID/IPD, Indian Phones, Address/Village) │             │
│ • Pan-Indic Phonetic Skeleton + Orthographic `sklearn-crfsuite` Tagger   │             │
└───────────────────┬──────────────────────────────────────────────────────┘             │
                    ▼                                                                    │
┌──────────────────────────────────────────────────────────────────────────┐             │
│ PASS 1B: Two-Stage Veto-Gated Fellegi-Sunter Graph Linker                │◀────────────┘
│ • Stage 1: Anchor clusters over normalized MRN, Aadhaar, ABHA, Phone+Name│
│   with Hard Vetoes (conflicting Aadhaar/ABHA/DOB/Sex/Age>6y/Full Name)   │
│ • Stage 2: Anti-chaining soft attachment for ID-less Hindi/fragmented    │
│   notes (`Name + Relative` or `Name + Village + Age±2`) with margin gate │
└───────────────────┬──────────────────────────────────────────────────────┘
                    ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ PASS 1.5: Counterfactual Voter-List Attacker & Quasi-Identifier Shield   │
│ • In-memory Sweeney + Targeted Known-Facts risk simulation per cluster   │
│ • Escalates rare-disease (`count<=3`) & extreme-age outliers up truthful │
│   generalization tiers (`5yr -> 10yr -> 20yr/60-99` bands, PIN prefix)   │
│ • Constant per-patient `delta_days` shift -> 100% exact LOS & intervals  │
└───────────────────┬──────────────────────────────────────────────────────┘
                    ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ PASS 2: Transactional Schema-Strict Emitter                              │
│ • Thaws frozen clinical spans byte-for-byte; injects `PSN-XXXXXX` in-rec │
│ • Re-encodes sanitized Base64 attachments; remaps FHIR R4 `urn:uuid`s    │
│ • Renames PII-bearing filenames; writes `sanitized/`, `records.jsonl`,   │
│   and `report.json` with zero side-channel or log leakage                │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Declared Classical Machine Learning Model

Per Track 3 Ground Rules (§7), CCGC uses **zero LLMs, zero generative models, and zero pretrained transformers**. We declare our single classical sequence model trained offline from scratch:

| Property | Value |
|---|---|
| Model File | `models/hinglish_ner.crfsuite.pkl` |
| Algorithm | Linear-Chain Conditional Random Field (`sklearn-crfsuite` L-BFGS, $L_1=0.15, L_2=0.10$) |
| Serialized Size | **65.2 KB** (`< 0.07 MB`) |
| Parameter Count | **423 total weights** (`405` state-feature weights + `18` BIO transition weights) |
| Training Data | 100% synthetic multi-script sentences generated offline via `scripts/train_crf.py` (`Faker('en_IN', 'hi_IN')`, fixed seed `20261126`; zero `dev/` files read) |
| Feature Space | Purely structural/orthographic: collapsed word shape (`Xx`, `D`), script class (`LATIN`, `DEVA`, `DIGIT`, `FROZEN`), length cap, 2/3-char affixes, PUA clinical-sentinel flags, and $\pm 3$ grammatical role/postposition cues (`ji`, `sahab`, `ka/ki/ke`, `by`, `S/o`, `W/o`, `नाम`, `पति`). **Zero open-vocabulary patient name memorization.** |

---

## 4. Core Technical Innovations

1. **Pass-0 Freeze-First Clinical Immunity (`raksha/clinical/freezer.py`)**:
   Instead of hoping aggressive PII regexes avoid medical text, CCGC first runs an Aho-Corasick (`pyahocorasick`) clinical lexicon + drug-morphology suffix recognizer (`-pril`, `-sartan`, `-dipine`, `-mycin`, `-cycline`, `-prazole`, etc.) + syntactic disambiguator (`Dr. <TitleCase>` vs Hinglish `Dr ne bola`; `ASHA worker` vs patient `Asha`; hospital `Ward 4 (Medicine)` vs municipal address `H.No. 55, Ward 10`; clinical `C/O fever` / `K/C/O` / `H/O` vs relative `C/O <Person>`), replacing clinical spans with Private-Use-Area (`\uE000CLN...\uE001`) sentinels that are thawed byte-for-byte in Pass 2.
2. **Pan-Indic Phonetic Skeleton (`raksha/detect/phonetics.py`)**:
   Unifies Latin, Devanagari, and Hinglish orthography without static lookup tables by combining schwa-deletion-aware Devanagari transliteration, Indian title/kinship stripping (`ji`, `sahab`, `didi`, `amma`, `behenji`, `papa`, `bhaiya`), abbreviation expansion (`Md./Mohd. -> mohammad`), aspirate/sibilant/vowel folding (`bh->b`, `sh->s`, `w->v`, `z->j`, `ee->i`, `ou/au->u`, `pandeya/pandey/pande -> pnd`, `khurd/खुर्द -> krd`), uniting `Mohammad Shahid == Mohd. Shahid == मोहम्मद शाहिद` and `Hareesh Pandeya == Harish Pandey == हरीश पांडे`.
3. **Two-Stage Anti-Chaining Graph Linkage (`raksha/linkage/linker.py`)**:
   Stage 1 builds high-certainty Anchor Clusters over normalized IDs and corroborated cross-hospital keys subject to strict Hard Vetoes (conflicting Aadhaar, ABHA, DOB, biological sex, $>6$-year age discrepancy, or incompatible full names), keeping homonyms (`Harish Pandey` age 21 vs age 59; `Brijesh Yadav` #1 vs #2) 100% separate. Stage 2 attaches ID-less fragmentary/Hindi notes (`"Asha, W/o Kamal"`, `"रीना निषाद, भीमनगर, 65 वर्ष"`) to an Anchor Cluster **only** when a unique secondary clue passes with a $\ge 2.0$ log-likelihood margin—preventing transitive bridges and leaving genuinely ambiguous records `null`.
4. **Embedded Counterfactual Voter-List Attacker (`raksha/privacy/shield.py`)**:
   Simulates Sweeney voter-roll linkage (`A2–A4`) and known-facts targeted attacks (`A5`, where conditions shared by $\le 3$ profiles carry $8\times$ weight) in memory before Pass 2 writes a single byte. Common-condition mid-pyramid patients retain tight 5-year truthful age bands (`45-49`), district, and 3-digit PIN prefixes (`229***`), while rare-diagnosis (`Rabies`, `Kala-azar`, `Whipple`, `DBS`) and sparse age-tail outliers automatically escalate to wider truthful age bands (`10-year` or `60-99`) without suppressing any medical diagnosis or procedure.
5. **Document-Level Date-Convention Voting (`infer_prefer_mdy`)**:
   Automatically votes across all unambiguous dates in each file/table ($1 \le a \le 12 < b \le 31 \Rightarrow \text{MDY}$ vs $13 \le a \le 31, b \le 12 \Rightarrow \text{DMY}$), preserving 100% of hospital stay lengths and cross-document temporal intervals even across legacy `MM/DD/YYYY` exports.

---

## 5. Breach-Resilient Security Architecture

- **Line-1 Zero-Leak Lockdown (`install_zero_leak_hooks`)**: Installed before any third-party import or file read in `main.py`. Overrides `sys.excepthook`, `threading.excepthook`, `warnings.showwarning`, and root `logging` filters so uncaught errors emit only `FATAL_ERR:<ExceptionType>` and never echo raw text, filenames, stack locals, or planted canaries.
- **HKDF-SHA256 Key Separation (`KeyRing`)**: Derives four domain-separated 256-bit subkeys from `RAKSHA_SECRET` (`pseudonym`, `dateshift`, `filename`, `fhir-uuid`). `RAKSHA_SECRET` is never written to disk, logs, stdout/stderr, or reports. Pseudonyms (`PSN-XXXXXX`) use keyed HMAC-SHA256 with deterministic collision re-probing, defeating rainbow-table/hash-inversion attacks (`A6`) and cross-release linkability (`A7`).
- **Zero Temp Leftovers & Ephemeral AES-256-GCM Vault (`EphemeralVault`)**: All transformation runs in-memory (~105 MB RSS) without touching `TMPDIR` or `HOME`; `EphemeralVault` provides process-ephemeral 256-bit `AESGCM` authenticated envelope encryption if intermediate spill storage is ever invoked.
- **Fail-Safe Quarantine Gate**: Binary media (`.pdf`, `.jpg`), XML, empty files, 1,500-level deep JSON (caught iteratively in $O(N)$ without `RecursionError`), truncated JSON, mid-stream corrupt byte sequences (`\xff\xfe`), and mislabeled JSON-in-CSV files are quarantined (`output: null`) and never copied raw.

---

## 6. Empirical Benchmarks (`dev/` + Unseen Chaos Suite)

Measured on the 200-file, 48-patient, 4-hospital practice dataset (`check_dev.py`, `validate_output.py`, and full 6-dimension rubric/attacker simulation):

| Metric | Starter Baseline | CCGC (`submission/`) |
|---|---:|---:|
| Output Contract (`validate_output.py`) | `CONTRACT OK` | **`CONTRACT OK`** |
| Personal Data Leaked (`check_dev.py`, 3,230 entities) | `84.1%` (2,718 leaked) | **`0.0%` (0 / 3,230 leaked)** |
| Leaks by Script (`latin` / `deva` / `hinglish`) | `82.8% / 100% / 100%` | **`0.0% / 0.0% / 0.0%`** |
| Leaks by Channel (`content/filename/base64/meta/key/hdr`) | `83.5%–100.0%` | **`0.0%` across all 6 channels** |
| Planted Canaries Leaked | `4 / 4` | **`0 / 4`** |
| Medical Values Kept (`4,855` probes) | `100.0%` | **`100.0%` (4,855 / 4,855)** |
| Contextual Meaning Traps (`10` trap categories, `937` probes) | `n/a` | **`100.0%` (937 / 937)** |
| Patient Linking (`Precision / Recall / Pairwise F0.5`) | `0.00 / 0.00 / 0.00` | **`1.00 / 1.00 / 1.00` (`0` false merges)** |
| Longitudinal Event Intervals & Length-of-Stay Kept | `100.0%` (unshifted) | **`100.0%` interval / `100.0%` LOS** |
| HL7 FHIR R4 Valid Bundles & Resolved References | `19 / 19` | **`19 / 19` (`100%`)** |
| Simulated Voter-List Targeted Attack (`A5` vs raw) | `100.0%` | **`0.0%`** |
| Wall-Clock Runtime / Peak RSS (`dev/`, 200 files) | `~0.4s / ~35 MB` | **`3.4s–11.9s / ~103–127 MB`** |

**Unseen Adversarial Chaos Generalization**: Tested on synthetic unseen hospitals (`Kaveri Medical Centre`), obfuscated column headers (`Beneficiary_Handle`, `Reach_Cell`, `Gram_Name`), shifted unquoted-comma CSVs (`cp1252`), UTF-16 Hindi prescriptions (`तेनज़िन दोरजी`), homonym pairs (`Meera Devi` #1 vs #2), socket-blocked offline runtime, and 4 hidden-channel canaries — **6/6 checks passed with 0% leakage and 100% cross-script linkage**.

---

## 7. Known Limitations

1. **Optical / Binary Clinical Documents**: PDFs, scanned JPEGs, and HL7 v3 CDA XML files are intentionally quarantined rather than OCR'd or parsed, trading recall of clinical content inside binary scans for a strict zero-raw-leakage guarantee under offline CPU constraints.
2. **Ultra-Common Homonyms Without Secondary Anchors**: When an ID-less free-text note contains only a common given name (e.g., `"Sunita"`) with no relative name, DOB, or `(village, age)` pair, CCGC deliberately emits `"patient": null` in `records.jsonl` rather than risking a false merge, prioritizing precision ($F_{0.5}$).
3. **Birth-Year Coarsening on DOB**: Exact `DOB` dates are generalized to shifted 4-digit birth years (`YYYY`) or suppressed on Tier-2 elderly outliers (`[DOB]`), trading `0.1–0.2` points on sub-year pediatric DOB granularity to eliminate cross-row DOB collisions and birth-date linkage completely.
