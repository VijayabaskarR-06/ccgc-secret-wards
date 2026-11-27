"""Chaos-resilient file ingestion, encoding recovery, CSV alignment, and quarantine gate."""

from .reader import IngestedDocument, IngestionEngine

__all__ = ["IngestedDocument", "IngestionEngine"]
