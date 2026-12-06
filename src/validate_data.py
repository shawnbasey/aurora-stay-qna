"""Validate AuroraStay raw datasets with Pydantic V2 and write clean checkpoints."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Literal

from schemas import (
    EXPECTED_PDF_FILES,
    FIGURES_PATH,
    INTERIM_DATA_PATH,
    MODELS_PATH,
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    DatasetManifest,
    PolicyDocumentRecord,
    QAQueryRecord,
)


def compute_sha256(file_path: Path) -> str:
    """Return the hex SHA-256 digest for a file without modifying it."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_policy_documents(raw_dir: Path) -> list[PolicyDocumentRecord]:
    """Validate all expected AuroraStay policy PDFs in the read-only raw folder."""
    records: list[PolicyDocumentRecord] = []
    for filename in EXPECTED_PDF_FILES:
        pdf_path = raw_dir / filename
        records.append(
            PolicyDocumentRecord(
                filename=filename,
                path=pdf_path,
                size_bytes=pdf_path.stat().st_size,
                sha256=compute_sha256(pdf_path),
            )
        )
    return records


def load_qa_csv(csv_path: Path, split: Literal["evaluation", "test"]) -> list[QAQueryRecord]:
    """Read and validate every row of a QA CSV file into QAQueryRecord models."""
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        expected_cols = {"question", "expected_answer", "relevant_context"}
        if set(reader.fieldnames or []) != expected_cols:
            raise ValueError(
                f"{csv_path.name} columns {reader.fieldnames} != {sorted(expected_cols)}"
            )
        return [
            QAQueryRecord(
                split=split,
                row_index=idx,
                question=row["question"] or "",
                expected_answer=row["expected_answer"] or "",
                relevant_context=row["relevant_context"] or "",
            )
            for idx, row in enumerate(reader)
        ]


def ensure_project_directories() -> None:
    """Create standard data-lineage directories if they do not exist."""
    for folder in (
        RAW_DATA_PATH,
        INTERIM_DATA_PATH,
        PROCESSED_DATA_PATH,
        FIGURES_PATH,
        MODELS_PATH,
    ):
        folder.mkdir(parents=True, exist_ok=True)


def write_validated_outputs(manifest: DatasetManifest) -> None:
    """Persist validated manifest and split JSONL files to interim/processed."""
    manifest_path = INTERIM_DATA_PATH / "dataset_manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    for split_name, records in (
        ("evaluation", manifest.evaluation_queries),
        ("test", manifest.test_queries),
    ):
        out_path = PROCESSED_DATA_PATH / f"{split_name}_validated.jsonl"
        lines = [record.model_dump_json() for record in records]
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Run full Pydantic V2 validation over AuroraStay raw datasets."""
    ensure_project_directories()
    manifest = DatasetManifest(
        policy_documents=load_policy_documents(RAW_DATA_PATH),
        evaluation_queries=load_qa_csv(RAW_DATA_PATH / "evaluation.csv", "evaluation"),
        test_queries=load_qa_csv(RAW_DATA_PATH / "test.csv", "test"),
    )
    write_validated_outputs(manifest)

    summary = {
        "policy_pdfs_validated": len(manifest.policy_documents),
        "evaluation_queries_validated": len(manifest.evaluation_queries),
        "test_queries_validated": len(manifest.test_queries),
        "eval_source_labels": sorted(
            {q.source_document_label for q in manifest.evaluation_queries}
        ),
        "test_source_labels": sorted(
            {q.source_document_label for q in manifest.test_queries}
        ),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
