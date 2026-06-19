"""
Utility script to summarize QC metrics for cells labeled as 'Unknown'.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_H5AD = PROJECT_ROOT / "data" / "processed" / "meningioma_scrnaseq_annotated.h5ad"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "tables"


def _safe_mean(series: pd.Series) -> float:
    return float(series.dropna().mean()) if not series.dropna().empty else float("nan")


def _safe_median(series: pd.Series) -> float:
    return float(series.dropna().median()) if not series.dropna().empty else float("nan")


def summarize_unknown_cells(
    annotated_path: Path,
    output_dir: Path,
    label_column: str = "cell_type_annotation",
    label_value: str = "Unknown",
) -> dict[str, Path]:
    """
    Generate QC summaries for cells with a given label.

    Parameters
    ----------
    annotated_path : Path
        Path to annotated AnnData (.h5ad) file.
    output_dir : Path
        Directory where summary tables will be written.
    label_column : str
        Column in `adata.obs` containing labels.
    label_value : str
        Label value to filter on (default: 'Unknown').

    Returns
    -------
    dict
        Mapping of summary name to generated file path.
    """
    if not annotated_path.exists():
        raise FileNotFoundError(f"Annotated file not found: {annotated_path}")

    adata = ad.read_h5ad(annotated_path)
    # Work around stdout redirection on Windows introduced by some AnnData readers
    import sys
    sys.stdout = sys.__stdout__
    obs = adata.obs.copy()

    if label_column not in obs.columns:
        raise KeyError(f"Column '{label_column}' not found in adata.obs")

    obs["sample_id"] = obs.get("sample_id", "NA").astype(str)
    obs["patient_id"] = obs.get("patient_id", "NA").astype(str)

    unknown = obs[obs[label_column] == label_value].copy()
    if unknown.empty:
        raise ValueError(f"No cells labeled '{label_value}' found in column '{label_column}'.")

    output_dir.mkdir(parents=True, exist_ok=True)

    def _aggregate(group: pd.DataFrame, total_lookup: pd.Series, global_total: int) -> pd.DataFrame:
        rows = []
        for key, df in group:
            key_str = str(key)
            total_cells = int(total_lookup.get(key_str, len(df)))
            rows.append(
                {
                    "group": key_str,
                    "unknown_cells": int(len(df)),
                    "total_cells": total_cells,
                    "pct_unknown_in_group": float(len(df) / total_cells * 100) if total_cells else 0.0,
                    "pct_unknown_global": float(len(df) / global_total * 100) if global_total else 0.0,
                    "mean_n_genes_by_counts": _safe_mean(df.get("n_genes_by_counts", pd.Series(dtype=float))),
                    "median_n_genes_by_counts": _safe_median(df.get("n_genes_by_counts", pd.Series(dtype=float))),
                    "mean_total_counts": _safe_mean(df.get("total_counts", pd.Series(dtype=float))),
                    "median_total_counts": _safe_median(df.get("total_counts", pd.Series(dtype=float))),
                    "mean_pct_counts_mt": _safe_mean(df.get("pct_counts_mt", pd.Series(dtype=float))),
                    "mean_pct_counts_rp": _safe_mean(df.get("pct_counts_rp", pd.Series(dtype=float))),
                }
            )
        return pd.DataFrame(rows).sort_values("unknown_cells", ascending=False).reset_index(drop=True)

    sample_counts = obs.groupby("sample_id").size()
    patient_counts = obs.groupby("patient_id").size()
    global_total = len(unknown)

    sample_summary = _aggregate(
        unknown.groupby("sample_id"),
        sample_counts,
        global_total,
    )
    patient_summary = _aggregate(
        unknown.groupby("patient_id"),
        patient_counts,
        global_total,
    )

    sample_path = output_dir / "unknown_cells_qc_by_sample.csv"
    patient_path = output_dir / "unknown_cells_qc_by_patient.csv"
    sample_summary.to_csv(sample_path, index=False)
    patient_summary.to_csv(patient_path, index=False)

    return {"sample": sample_path, "patient": patient_path}


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize QC metrics for Unknown cells.")
    parser.add_argument(
        "--annotated",
        type=Path,
        default=DEFAULT_H5AD,
        help="Path to annotated .h5ad file (default: data/processed/meningioma_scrnaseq_annotated.h5ad)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for output CSVs (default: results/tables)",
    )
    parser.add_argument(
        "--label-column",
        type=str,
        default="cell_type_annotation",
        help="Observation column containing labels (default: cell_type_annotation)",
    )
    parser.add_argument(
        "--label",
        type=str,
        default="Unknown",
        help="Label value to summarize (default: Unknown)",
    )

    args = parser.parse_args()

    outputs = summarize_unknown_cells(
        annotated_path=args.annotated,
        output_dir=args.output_dir,
        label_column=args.label_column,
        label_value=args.label,
    )

    for key, path in outputs.items():
        print(f"{key}_summary -> {path}")


if __name__ == "__main__":
    main()

