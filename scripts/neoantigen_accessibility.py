"""
Neoantigen-HLA binder prediction and microanatomic accessibility summary

This utility performs two analyses for the current top-ranked CAR-T targets:
1. Fetches canonical protein sequences, enumerates short peptides, and queries
   the IEDB NetMHCpan API to obtain predicted HLA class I binding affinities.
2. Computes per-compartment expression summaries from the single-cell dataset
   to approximate microanatomic accessibility.
"""
from __future__ import annotations

import io
import math
import textwrap
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import h5py
import numpy as np
import pandas as pd
import requests

import sys

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils.h5ad_reader import read_h5ad_with_h5py

DATA_DIR = Path("data")
RESULTS_TABLE = Path("results/tables/final_ensemble_ranked_targets_validated_no_ribosomal.csv")
OUTPUT_TABLE_DIR = Path("results/tables")
H5AD_PATH = DATA_DIR / "processed/meningioma_scrnaseq_annotated.h5ad"

IEDB_API = "http://tools-cluster-interface.iedb.org/tools_api/mhci/"
ALLELES = [
    "HLA-A*02:01",
    "HLA-A*24:02",
    "HLA-B*07:02",
    "HLA-C*07:02",
]
PEPTIDE_LENGTHS = [8, 9, 10]
CHUNK_SIZE = 100  # Maximum peptides to send per API call
TOP_TARGETS = 5
MAX_PEPTIDES_PER_GENE = 300


@dataclass
class Peptide:
    gene_name: str
    gene_symbol: str
    start: int  # 1-based
    length: int
    sequence: str

    @property
    def fasta_header(self) -> str:
        return f"{self.gene_symbol}|{self.gene_name}|{self.start}|{self.length}"


def load_top_targets(path: Path, top_n: int) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "gene_symbol" not in df.columns:
        df["gene_symbol"] = df["gene_name"]
    return df.head(top_n)[["gene_name", "gene_symbol", "combined_car_t_score"]].copy()


def fetch_uniprot_sequence(gene_symbol: str) -> str | None:
    query = f"(gene_exact:{gene_symbol} AND organism_id:9606 AND reviewed:true)"
    url = "https://rest.uniprot.org/uniprotkb/stream"
    params = {"format": "fasta", "query": query, "size": 1}
    resp = requests.get(url, params=params, timeout=30)
    if resp.status_code != 200 or not resp.text.strip():
        return None
    lines = [
        line.strip()
        for line in resp.text.splitlines()
        if line and not line.startswith(">")
    ]
    return "".join(lines) if lines else None


def generate_peptides(
    sequence: str, gene_name: str, gene_symbol: str, lengths: Sequence[int]
) -> List[Peptide]:
    peptides: List[Peptide] = []
    clean_sequence = sequence.replace(" ", "").replace("\n", "")
    for length in lengths:
        if len(clean_sequence) < length:
            continue
        for idx in range(len(clean_sequence) - length + 1):
            seq = clean_sequence[idx : idx + length]
            if "X" in seq or "B" in seq or "Z" in seq or "J" in seq:
                continue
            peptides.append(
                Peptide(
                    gene_name=gene_name,
                    gene_symbol=gene_symbol,
                    start=idx + 1,
                    length=length,
                    sequence=seq,
                )
            )
    return peptides


def chunked(iterable: Sequence[Peptide], chunk_size: int) -> Iterable[List[Peptide]]:
    for i in range(0, len(iterable), chunk_size):
        yield list(iterable[i : i + chunk_size])


def call_iedb_api(peptide_batch: Sequence[Peptide], allele: str) -> pd.DataFrame:
    fasta = "".join(
        f">{pep.fasta_header}\n{textwrap.fill(pep.sequence, width=60)}\n"
        for pep in peptide_batch
    )
    data = {
        "method": "netmhcpan_ba",
        "sequence_text": fasta,
        "allele": allele,
        "length": str(peptide_batch[0].length),
    }
    resp = requests.post(IEDB_API, data=data, timeout=60)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text), sep="\t")
    df["peptide_id"] = [pep.fasta_header for pep in peptide_batch]
    return df


def predict_hla_binding(peptides: Sequence[Peptide]) -> pd.DataFrame:
    all_results: List[pd.DataFrame] = []
    peptides_by_length = defaultdict(list)
    for pep in peptides:
        peptides_by_length[pep.length].append(pep)

    for length, pep_list in peptides_by_length.items():
        for allele in ALLELES:
            for batch in chunked(pep_list, CHUNK_SIZE):
                try:
                    df = call_iedb_api(batch, allele=allele)
                except Exception as exc:  # pragma: no cover - network failures
                    print(f"[WARN] IEDB request failed for {allele}, len={length}: {exc}")
                    continue
                df["allele"] = allele
                df["length"] = length
                all_results.append(df)

    if not all_results:
        return pd.DataFrame()

    combined = pd.concat(all_results, ignore_index=True)
    combined[["gene_symbol", "gene_name", "start", "orig_len"]] = (
        combined["peptide_id"]
        .str.split("|", expand=True)
        .rename(columns={0: "gene_symbol", 1: "gene_name", 2: "start", 3: "orig_len"})
    )
    combined["start"] = combined["start"].astype(int)
    combined["orig_len"] = combined["orig_len"].astype(int)
    return combined


def compute_microanatomic_metrics(
    genes: Sequence[str],
) -> pd.DataFrame:
    meta = read_h5ad_with_h5py(
        H5AD_PATH,
        load_X=False,
        load_obs=True,
        load_var=False,
    )
    obs = meta["obs"].copy()
    obs["cell_type_annotation"] = obs.get("cell_type_annotation", "Unknown").astype(str)
    obs["sample_type"] = obs.get("sample_type", "Unknown").astype(str)
    obs["patient_id"] = obs.get("patient_id", "").astype(str)

    var_names = meta["var_names"]
    var_lookup = {name: idx for idx, name in enumerate(var_names)}

    summaries: List[pd.DataFrame] = []
    with h5py.File(H5AD_PATH, "r") as handle:
        X = handle["X"]
        for gene in genes:
            if gene not in var_lookup:
                continue
            col_idx = var_lookup[gene]
            expr = np.asarray(X[:, col_idx], dtype=np.float32)
            df = pd.DataFrame(
                {
                    "expr": expr,
                    "cell_type": obs["cell_type_annotation"].values,
                    "sample_type": obs["sample_type"].values,
                }
            )
            df["is_expressed"] = (df["expr"] > 0).astype(float)

            cell_type_summary = (
                df.groupby("cell_type")
                .agg(
                    mean_expression=("expr", "mean"),
                    pct_cells_expressing=("is_expressed", "mean"),
                )
                .reset_index()
            )
            cell_type_summary["pct_cells_expressing"] *= 100.0
            cell_type_summary["gene_name"] = gene

            region_summary = (
                df.groupby("sample_type")
                .agg(
                    mean_expression=("expr", "mean"),
                    pct_cells_expressing=("is_expressed", "mean"),
                )
                .reset_index()
            )
            region_summary["pct_cells_expressing"] *= 100.0
            region_summary["gene_name"] = gene
            region_summary = region_summary.rename(columns={"sample_type": "cell_type"})

            combined = pd.concat([cell_type_summary, region_summary], ignore_index=True)
            summaries.append(combined)

    if not summaries:
        return pd.DataFrame()

    return pd.concat(summaries, ignore_index=True)


def summarize_best_accessibility(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty:
        return metrics
    metrics = metrics.sort_values(
        ["gene_name", "pct_cells_expressing"], ascending=[True, False]
    )
    top_compartments = (
        metrics.groupby("gene_name")
        .head(3)
        .rename(columns={"cell_type": "compartment"})
    )
    return top_compartments


def main() -> None:
    OUTPUT_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    targets = load_top_targets(RESULTS_TABLE, TOP_TARGETS)
    print(f"Loaded {len(targets)} top targets.")

    peptide_records: List[Peptide] = []
    sequence_records = []
    for _, row in targets.iterrows():
        symbol = row["gene_symbol"]
        print(f"Fetching UniProt sequence for {symbol}...")
        seq = fetch_uniprot_sequence(symbol)
        if not seq:
            print(f"[WARN] No sequence found for {symbol}")
            continue
        sequence_records.append(
            {
                "gene_name": row["gene_name"],
                "gene_symbol": symbol,
                "length": len(seq),
            }
        )
        peptides = generate_peptides(seq, row["gene_name"], row["gene_symbol"], PEPTIDE_LENGTHS)
        if len(peptides) > MAX_PEPTIDES_PER_GENE:
            step = max(1, len(peptides) // MAX_PEPTIDES_PER_GENE)
            peptides = peptides[::step][:MAX_PEPTIDES_PER_GENE]
            print(
                f"Downsampled peptides for {symbol} to {len(peptides)} "
                f"(step size {step})."
            )
        peptide_records.extend(peptides)
        print(f"Generated {len(peptides)} peptides for {symbol}")

    if not peptide_records:
        print("No peptides generated; aborting.")
        return

    peptide_predictions = predict_hla_binding(peptide_records)
    if not peptide_predictions.empty:
        peptide_predictions["binder_strength"] = pd.cut(
            peptide_predictions["ic50"],
            bins=[0, 50, 150, 500, math.inf],
            labels=["Strong", "Moderate", "Weak", "Very Weak"],
        )
        binder_table = peptide_predictions[
            peptide_predictions["ic50"] <= 500
        ].copy()
        binder_out = OUTPUT_TABLE_DIR / "top_targets_hla_binders.csv"
        binder_table.to_csv(binder_out, index=False)
        print(
            f"Saved binder predictions to {binder_out} "
            f"({len(binder_table)} high-confidence peptides)."
        )
    else:
        print("No IEDB predictions available.")

    metrics = compute_microanatomic_metrics(targets["gene_name"].tolist())
    if not metrics.empty:
        metrics_out = OUTPUT_TABLE_DIR / "top_targets_microanatomic_accessibility.csv"
        metrics.to_csv(metrics_out, index=False)
        print(f"Saved microanatomic metrics to {metrics_out} ({len(metrics)} rows).")

        summary_out = OUTPUT_TABLE_DIR / "top_targets_microanatomic_summary.csv"
        summarize_best_accessibility(metrics).to_csv(summary_out, index=False)
        print(f"Saved summarized accessibility to {summary_out}")
    else:
        print("Microanatomic metrics could not be computed (no matching genes).")

    seq_out = OUTPUT_TABLE_DIR / "top_targets_sequence_metadata.csv"
    pd.DataFrame(sequence_records).to_csv(seq_out, index=False)
    print(f"Saved sequence metadata to {seq_out}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover - debugging aid
        import traceback

        Path("tmp_neo_exception.log").write_text(traceback.format_exc())
        raise

