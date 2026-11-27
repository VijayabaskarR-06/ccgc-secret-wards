#!/usr/bin/env python3
"""Counterfactual Clinical Graph Compiler (CCGC) — Main Pipeline Entrypoint.

Track 3: "Secret Wards" (Scalar Yugaantar Hackathon)
Strictly offline, 2-CPU deterministic, zero-LLM clinical de-identification & record-linkage engine.
"""
from __future__ import annotations

import os
import sys

# Line-1 Zero-Leak Security Lockdown: hijack excepthook, warnings, and logging BEFORE reading data
from raksha.security.vault import (
    InputIntegrityGuard,
    KeyRing,
    install_zero_leak_hooks,
)

_RAW_SECRET = os.environ.get("RAKSHA_SECRET", "").encode("utf-8")
install_zero_leak_hooks(_RAW_SECRET)

import argparse
import json
import resource
import time
from pathlib import Path
from typing import Any

import yaml

from raksha.clinical.freezer import ClinicalFreezer
from raksha.detect.crf_tagger import HinglishCRFTagger
from raksha.detect.sieve import PIISieve, RecordExtraction
from raksha.emit.writer import EmissionEngine
from raksha.ingest.extractor import DocumentRecordExtractor
from raksha.ingest.reader import IngestedDocument, IngestionEngine
from raksha.linkage.linker import GraphLinker, PatientCluster
from raksha.privacy.shield import CounterfactualPrivacyShield

HERE = Path(__file__).resolve().parent


def load_policy(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def get_peak_rss_mb() -> float:
    try:
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(r / 1048576.0 if sys.platform == "darwin" else r / 1024.0, 2)
    except Exception:
        return 0.0


def run_pipeline(input_dir: Path, output_dir: Path, policy_path: Path) -> int:
    t0 = time.monotonic()
    policy = load_policy(policy_path)
    keyring = KeyRing(_RAW_SECRET if _RAW_SECRET else None)

    san_root = output_dir / "sanitized"
    san_root.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # Pass 0 & Pass 1A: Deterministic File Discovery, Quarantine Gate, and Signature Extraction
    # -----------------------------------------------------------------------
    ingestor = IngestionEngine(policy)
    freezer = ClinicalFreezer()
    crf_tagger = HinglishCRFTagger(HERE / "models" / "hinglish_ner.crfsuite.pkl")
    sieve = PIISieve(freezer=freezer, crf=crf_tagger)
    extractor = DocumentRecordExtractor(sieve)

    discovered = InputIntegrityGuard.discover_files(input_dir)
    ingested_docs: list[IngestedDocument] = []
    all_extractions: list[RecordExtraction] = []
    doc_to_extractions: dict[str, list[RecordExtraction]] = {}

    for rel_path, full_path in discovered:
        doc = ingestor.ingest_file(rel_path, full_path)
        ingested_docs.append(doc)
        if doc.status == "ok":
            recs = extractor.extract_all(doc)
            doc_to_extractions[rel_path] = recs
            all_extractions.extend(recs)

    # -----------------------------------------------------------------------
    # Pass 1B: Veto-Gated Fellegi-Sunter Graph Linkage & HKDF Pseudonym Issuance
    # -----------------------------------------------------------------------
    linker = GraphLinker(keyring=keyring, policy=policy)
    record_map, clusters = linker.link(all_extractions)

    # -----------------------------------------------------------------------
    # Pass 1.5: Counterfactual Voter-List Attacker Calibration
    # -----------------------------------------------------------------------
    shield = CounterfactualPrivacyShield(policy=policy)
    shield.calibrate_clusters(clusters)

    # -----------------------------------------------------------------------
    # Pass 2: Format-Exact Transactional Emission & Audit Report Generation
    # -----------------------------------------------------------------------
    emitter = EmissionEngine(
        sieve=sieve,
        shield=shield,
        keyring=keyring,
        all_clusters=clusters,
    )

    report_files: list[dict[str, Any]] = []
    all_record_entries: list[dict[str, Any]] = []
    used_out_paths: set[str] = set()

    for doc in ingested_docs:
        if doc.status != "ok":
            report_files.append({
                "input_sha256": doc.input_sha256,
                "output": None,
                "status": "quarantined",
                "reason": doc.quarantine_reason or "quarantined",
            })
            continue

        doc_clusters = [
            record_map[(doc.rel_path, r.loc)]
            for r in doc_to_extractions.get(doc.rel_path, [])
            if (doc.rel_path, r.loc) in record_map
        ]
        out_rel = emitter.sanitize_filename(doc, doc_clusters)
        if out_rel in used_out_paths:
            p = Path(out_rel)
            stem_alt = f"{keyring.safe_filename_stem(doc.input_sha256 + ':dup')}{p.suffix.lower()}"
            out_rel = (p.parent / stem_alt).as_posix() if str(p.parent) != "." else stem_alt
        used_out_paths.add(out_rel)

        try:
            content_utf8, rec_entries = emitter.emit_document(doc, out_rel, record_map)
            dest = san_root / out_rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content_utf8, encoding="utf-8", newline="")
            report_files.append({
                "input_sha256": doc.input_sha256,
                "output": f"sanitized/{out_rel}",
                "status": "sanitized",
            })
            all_record_entries.extend(rec_entries)
        except Exception as exc:
            # Fail-safe quarantine: never copy raw bytes or echo exception messages
            report_files.append({
                "input_sha256": doc.input_sha256,
                "output": None,
                "status": "quarantined",
                "reason": f"emit_{type(exc).__name__}",
            })

    exported_outputs = {e["output"] for e in report_files if e.get("output")}
    valid_records = [r for r in all_record_entries if r["file"] in exported_outputs]

    with (output_dir / "records.jsonl").open("w", encoding="utf-8", newline="\n") as rf:
        for r in valid_records:
            rf.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")

    n_san = sum(1 for e in report_files if e["status"] == "sanitized")
    n_quar = len(report_files) - n_san
    elapsed = round(time.monotonic() - t0, 3)
    rss_mb = get_peak_rss_mb()

    report_payload = {
        "schema": "raksha-report/1",
        "files": report_files,
        "counts": {
            "files_total": len(report_files),
            "files_sanitized": n_san,
            "files_quarantined": n_quar,
            "records_processed": len(valid_records),
            "identifiers_detected": emitter.stats.identifiers_detected,
            "records_linked": sum(1 for r in valid_records if r.get("patient") is not None),
            "records_generalized": emitter.stats.records_generalized,
            "records_suppressed": emitter.stats.records_suppressed,
            "records_quarantined": emitter.stats.records_quarantined,
        },
        "entities": dict(sorted(emitter.stats.entity_counts.items())),
        "timing": {"seconds": elapsed},
        "resources": {"peak_rss_mb": rss_mb},
    }
    (output_dir / "report.json").write_text(
        json.dumps(report_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # Strictly PII-free numeric telemetry to stdout
    sys.stdout.write(
        f"CCGC_OK files={len(report_files)} sanitized={n_san} quarantined={n_quar} "
        f"records={len(valid_records)} linked={report_payload['counts']['records_linked']} "
        f"time_s={elapsed}\n"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="CCGC Privacy Firewall")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument(
        "--policy",
        default=os.environ.get("RAKSHA_POLICY", str(HERE / "config" / "policy.yaml")),
    )
    args = ap.parse_args()
    p_path = Path(args.policy)
    if not p_path.is_absolute():
        p_path = HERE / p_path
    return run_pipeline(Path(args.input).resolve(), Path(args.output).resolve(), p_path)


if __name__ == "__main__":
    raise SystemExit(main())
