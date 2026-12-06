"""Pydantic V2 schemas and constants for the AuroraStay RAG data pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

RANDOM_SEED = 42
RAW_DATA_PATH = Path("data/raw")
INTERIM_DATA_PATH = Path("data/interim")
PROCESSED_DATA_PATH = Path("data/processed")
FIGURES_PATH = Path("figures")
MODELS_PATH = Path("models")

EXPECTED_PDF_FILES: tuple[str, ...] = (
    "aurorastay_booking_terms_and_cancellation_policy.pdf",
    "aurorastay_guest_conduct_accessibility_and_resolution_guidelines.pdf",
    "aurorastay_refunds_and_additional_charges_guide.pdf",
    "aurorastay_room_and_property_information.pdf",
)


class PolicyDocumentRecord(BaseModel):
    """Validated metadata record for a read-only source policy PDF."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    filename: str = Field(..., min_length=5, pattern=r"^aurorastay_.*\.pdf$")
    path: Path
    size_bytes: int = Field(..., gt=0)
    sha256: str = Field(..., min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")

    @field_validator("path")
    @classmethod
    def must_exist_in_raw(cls, value: Path) -> Path:
        if not value.exists() or not value.is_file():
            raise ValueError(f"Policy PDF does not exist: {value}")
        if value.suffix.lower() != ".pdf":
            raise ValueError(f"Expected .pdf file, got: {value.suffix}")
        return value


class QAQueryRecord(BaseModel):
    """Validated benchmark/test query record from evaluation.csv or test.csv."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    split: Literal["evaluation", "test"]
    row_index: int = Field(..., ge=0)
    question: str = Field(..., min_length=10)
    expected_answer: str = Field(..., min_length=10)
    relevant_context: str = Field(..., min_length=10)

    @property
    def source_document_label(self) -> str:
        """Extract the leading document label before the first pipe delimiter."""
        return self.relevant_context.split("|", maxsplit=1)[0].strip()


class EvaluationThresholds(BaseModel):
    """Business success thresholds and composite score routing for AuroraStay POC."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    faithfulness_min: float = Field(default=0.85, ge=0.0, le=1.0)
    contextual_recall_min: float = Field(default=0.80, ge=0.0, le=1.0)
    contextual_precision_min: float = Field(default=0.75, ge=0.0, le=1.0)
    answer_relevancy_min: float = Field(default=0.75, ge=0.0, le=1.0)
    auto_answer_min: float = Field(default=0.75, ge=0.0, le=1.0)
    confident_share_min: float = Field(default=0.50, ge=0.0, le=1.0)

    @staticmethod
    def composite_score(
        faithfulness: float,
        contextual_recall: float,
        contextual_precision: float,
        answer_relevancy: float,
    ) -> float:
        """Compute weighted composite score used for Auto Answer vs Manual Lookup."""
        return (
            0.35 * faithfulness
            + 0.25 * contextual_recall
            + 0.20 * contextual_precision
            + 0.20 * answer_relevancy
        )


class DatasetManifest(BaseModel):
    """Top-level validated manifest of all raw inputs and split records."""

    model_config = ConfigDict(extra="forbid")

    random_seed: int = Field(default=RANDOM_SEED)
    policy_documents: list[PolicyDocumentRecord]
    evaluation_queries: list[QAQueryRecord]
    test_queries: list[QAQueryRecord]
    thresholds: EvaluationThresholds = Field(default_factory=EvaluationThresholds)

    @model_validator(mode="after")
    def verify_completeness_and_uniqueness(self) -> "DatasetManifest":
        found_pdfs = {doc.filename for doc in self.policy_documents}
        missing = set(EXPECTED_PDF_FILES) - found_pdfs
        if missing:
            raise ValueError(f"Missing expected policy PDFs: {sorted(missing)}")

        eval_q = [q.question for q in self.evaluation_queries]
        test_q = [q.question for q in self.test_queries]
        if len(eval_q) != len(set(eval_q)):
            raise ValueError("Duplicate questions found in evaluation.csv")
        if len(test_q) != len(set(test_q)):
            raise ValueError("Duplicate questions found in test.csv")
        overlap = set(eval_q) & set(test_q)
        if overlap:
            raise ValueError(f"Overlap between evaluation and test questions: {overlap}")
        return self
