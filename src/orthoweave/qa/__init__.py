"""Offline scientific QA evaluation and single-file HTML report generation."""

from orthoweave.qa.evaluator import evaluate_predictions
from orthoweave.qa.report import render_qa_html, write_qa_artifacts

__all__ = [
    "evaluate_predictions",
    "render_qa_html",
    "write_qa_artifacts",
]
