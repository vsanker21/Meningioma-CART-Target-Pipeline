"""
Add STRING network–derived pathway_* columns to ranked_car_t_targets.csv.

Uses the STRING enrichment API (GO / KEGG terms over the gene’s interaction
neighborhood). Each pathway bucket (same 12 as Figure 5) gets a score in [0, 1]
from the strongest matching enriched term (−log10 p, capped), plus a boost when
hallmark genes for that pathway appear in the enriched gene list.

Also resolves bare ENSG rows via STRING’s get_string_ids and caches results.

Caches:
  data/external/string_ensembl_preferred_name.csv
  data/external/string_pathway_enrichment_cache.csv

Usage:
  python scripts/add_ppi_pathway_scores_to_ranked.py
  python scripts/add_ppi_pathway_scores_to_ranked.py --no-save
"""
from __future__ import annotations

import argparse
import io
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from scripts.pathway_scores_for_figure import PATHWAY_GENE_SETS
from scripts.utils.config_loader import load_config

# Keywords to match STRING enrichment descriptions/categories to Figure 5 buckets
PATHWAY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Cell_Adhesion": (
        "adhesion",
        "integrin",
        "cadherin",
        "focal adhesion",
        "cell junction",
        "hemidesmosome",
        "extracellular matrix",
        "cell-matrix",
    ),
    "Immune_Response": (
        "immune",
        "interleukin",
        "cytokine",
        "inflamm",
        " t cell",
        "leukocyte",
        "antigen",
        "mhc",
        "interferon",
        "nf-kappa",
        "nfkb",
        "tlr",
        "lymphocyte",
        "macrophage",
    ),
    "Apoptosis": (
        "apopt",
        "caspase",
        "programmed cell death",
        "necrosis",
        "autophagy",
        "cell death",
    ),
    "Cell_Cycle": (
        "cell cycle",
        "mitotic",
        "mitosis",
        "replication",
        "chromosome segregat",
        "dna replication",
    ),
    "Angiogenesis": (
        "angiogen",
        "vasculogenesis",
        "blood vessel",
        "vegf",
        "endothel",
    ),
    "WNT_Signaling": ("wnt", "beta-catenin", "wingless", "canonical wnt"),
    "TGF_Beta": ("tgf", "smad", "bone morphogenetic", "bmp "),
    "MAPK_Signaling": (
        "mapk",
        "erk",
        "jnk",
        "p38",
        "ras ",
        "raf ",
        "mek",
    ),
    "PI3K_Akt": ("pi3k", "akt", "mtor", "pten", "phosphoinositide"),
    "JAK_STAT": ("jak", "stat", "interferon", "cytokine receptor"),
    "Metabolism": (
        "metaboli",
        "glycolysis",
        "oxidative phosphorylation",
        "redox",
        "mitochondri",
        "biosynthetic",
        "catabolic",
        "atp synthesis",
    ),
    "DNA_Repair": (
        "dna repair",
        "recombination",
        "nucleotide excision",
        "mismatch repair",
        "double-strand break",
    ),
}


def load_ensembl_to_symbol(project_root: Path, ranked: pd.DataFrame | None = None) -> dict[str, str]:
    out: dict[str, str] = {}
    ext = project_root / "data/external"
    if ext.exists():
        for path in sorted(ext.glob("*ensembl*symbol*.csv")):
            try:
                df = pd.read_csv(path)
            except Exception:
                continue
            if df.empty or len(df.columns) < 2:
                continue
            c_id = "ensembl_id" if "ensembl_id" in df.columns else df.columns[0]
            c_sym = "gene_symbol" if "gene_symbol" in df.columns else df.columns[1]
            for _, r in df.iterrows():
                ens = str(r[c_id]).strip()
                sym = str(r[c_sym]).strip()
                if ens.startswith("ENSG") and sym and not sym.startswith("ENSG"):
                    out.setdefault(ens, sym)
    if ranked is not None:
        for _, r in ranked.iterrows():
            ens = str(r.get("gene_name", "")).strip()
            sym = str(r.get("gene_symbol", "")).strip()
            if ens.startswith("ENSG") and sym and not sym.upper().startswith("ENSG"):
                out.setdefault(ens, sym)
    return out


def resolve_query_symbol(row: pd.Series, ens2sym: dict[str, str]) -> str | None:
    sym = str(row.get("gene_symbol", "") or "").strip()
    if sym and not sym.upper().startswith("ENSG"):
        return sym.upper()
    gid = str(row.get("gene_name", "") or "").strip()
    s = ens2sym.get(gid, "")
    if s:
        return s.upper()
    return None


def load_string_ensembl_cache(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    if "ensembl_id" not in df.columns or "preferredName" not in df.columns:
        return {}
    return {
        str(r["ensembl_id"]).strip(): str(r["preferredName"]).strip()
        for _, r in df.iterrows()
        if str(r["preferredName"]).strip()
    }


def fetch_string_preferred_name(ensembl_id: str, timeout: int = 25) -> str | None:
    try:
        r = requests.get(
            "https://string-db.org/api/json/get_string_ids",
            params={"identifiers": ensembl_id, "species": 9606, "limit": 1},
            timeout=timeout,
        )
        r.raise_for_status()
        data = r.json()
        if data and len(data) > 0:
            return str(data[0].get("preferredName") or "").strip() or None
    except Exception:
        return None
    return None


def ensure_symbols_for_ranked(
    ranked: pd.DataFrame,
    ens2sym: dict[str, str],
    project_root: Path,
    *,
    string_cache_path: Path | None = None,
    sleep_s: float = 0.2,
) -> dict[str, str | None]:
    if string_cache_path is None:
        string_cache_path = project_root / "data/external/string_ensembl_preferred_name.csv"
    sc = load_string_ensembl_cache(string_cache_path)

    def for_row(row: pd.Series) -> str | None:
        s = resolve_query_symbol(row, ens2sym)
        if s:
            return s
        gid = str(row.get("gene_name", "")).strip()
        if gid.startswith("ENSG") and gid in sc:
            return sc[gid].upper()
        return None

    missing = sorted(
        {
            str(r["gene_name"])
            for _, r in ranked.iterrows()
            if for_row(r) is None and str(r["gene_name"]).startswith("ENSG")
        }
    )
    for ens in tqdm(missing, desc="Resolve ENSG → symbol (STRING)"):
        if ens in sc:
            continue
        time.sleep(sleep_s)
        name = fetch_string_preferred_name(ens)
        if name:
            sc[ens] = name
    if sc:
        string_cache_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            [{"ensembl_id": k, "preferredName": v} for k, v in sorted(sc.items())]
        ).to_csv(string_cache_path, index=False)

    sym_by_gene: dict[str, str | None] = {}
    for _, r in ranked.iterrows():
        gid = str(r["gene_name"])
        s = resolve_query_symbol(r, ens2sym)
        if not s and gid.startswith("ENSG") and gid in sc:
            s = sc[gid].upper()
        sym_by_gene[gid] = s
    return sym_by_gene


def _parse_p_value(val) -> float:
    if pd.isna(val):
        return 1.0
    s = str(val).strip().replace("e", "E")
    try:
        return float(s)
    except ValueError:
        m = re.search(r"([0-9.]+[eE][+-]?[0-9]+)", s)
        if m:
            return float(m.group(1))
        return 1.0


def pathway_scores_from_string_enrichment(
    symbol: str,
    *,
    timeout: int = 90,
    max_retries: int = 6,
) -> dict[str, float]:
    """Scores in [0,1] from STRING neighborhood enrichment (GO/KEGG/reaction)."""
    url = "https://string-db.org/api/tsv/enrichment"
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            r = requests.get(
                url,
                params={"identifiers": symbol, "species": 9606},
                timeout=timeout,
            )
            if r.status_code == 429:
                wait = 12 + attempt * 8
                time.sleep(wait)
                continue
            r.raise_for_status()
            break
        except requests.RequestException as e:
            last_err = e
            time.sleep(5 + attempt * 4)
    else:
        print(f"[WARN] enrichment failed for {symbol}: {last_err}", file=sys.stderr)
        return {f"pathway_{k}": 0.0 for k in PATHWAY_GENE_SETS}

    df = pd.read_csv(io.StringIO(r.text), sep="\t")
    out: dict[str, float] = {f"pathway_{k}": 0.0 for k in PATHWAY_GENE_SETS}

    if df.empty:
        return out

    for _, row in df.iterrows():
        desc = str(row.get("description", "") or "").lower()
        cat = str(row.get("category", "") or "").lower()
        term = str(row.get("term", "") or "").lower()
        blob = f"{desc} {cat} {term}"
        p = _parse_p_value(row.get("p_value", 1.0))
        sig_all = float(np.clip(-np.log10(max(p, 1e-300)) / 25.0, 0.0, 1.0))

        for pathway, kws in PATHWAY_KEYWORDS.items():
            if any(kw in blob for kw in kws):
                out[f"pathway_{pathway}"] = max(out[f"pathway_{pathway}"], sig_all)

        # Boost when hallmark genes appear in STRING’s gene neighborhood list
        names_raw = str(row.get("preferredNames", "") or "").upper()
        genes_blob = {g.strip() for g in names_raw.replace(";", ",").split(",") if g.strip()}
        for pname, plist in PATHWAY_GENE_SETS.items():
            pset = {g.upper() for g in plist}
            if genes_blob & pset:
                out[f"pathway_{pname}"] = max(out[f"pathway_{pname}"], sig_all * 0.85)

    return out


def load_enrichment_cache(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str).str.upper()
    return df


def save_enrichment_cache(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    df.index = df.index.astype(str).str.upper()
    df.to_csv(path)


def add_ppi_pathway_scores(
    ranked: pd.DataFrame,
    project_root: Path,
    *,
    enrichment_cache_path: Path | None = None,
    sleep_s: float = 0.85,
) -> pd.DataFrame:
    ens2sym = load_ensembl_to_symbol(project_root, ranked=ranked)
    if enrichment_cache_path is None:
        enrichment_cache_path = project_root / "data/external/string_pathway_enrichment_cache.csv"

    drop_cols = [
        c
        for c in ranked.columns
        if c.startswith("pathway_") or c in ("pathway_count", "pathway_names")
    ]
    ranked = ranked.drop(columns=drop_cols, errors="ignore")

    sym_by_gene = ensure_symbols_for_ranked(ranked, ens2sym, project_root, sleep_s=sleep_s)
    unique_syms = sorted({s for s in sym_by_gene.values() if s})

    cache_df = load_enrichment_cache(enrichment_cache_path)
    cache_rows: dict[str, dict[str, float]] = {}
    if cache_df is not None:
        for sym in cache_df.index.astype(str):
            su = sym.upper()
            row = cache_df.loc[su]
            cache_rows[su] = {
                c: float(row[c])
                for c in cache_df.columns
                if c.startswith("pathway_")
            }

    cols = [f"pathway_{k}" for k in PATHWAY_GENE_SETS]
    for i, sym in enumerate(
        tqdm(unique_syms, desc="STRING enrichment → pathway scores")
    ):
        su = sym.upper()
        if su in cache_rows:
            continue
        time.sleep(sleep_s)
        scores = pathway_scores_from_string_enrichment(sym, timeout=90)
        cache_rows[su] = scores
        if (i + 1) % 3 == 0 and cache_rows:
            cache_out = pd.DataFrame.from_dict(cache_rows, orient="index")
            cache_out = cache_out[[c for c in cols if c in cache_out.columns]]
            save_enrichment_cache(enrichment_cache_path, cache_out)

    if cache_rows:
        cache_out = pd.DataFrame.from_dict(cache_rows, orient="index")
        cache_out = cache_out[[c for c in cols if c in cache_out.columns]]
        save_enrichment_cache(enrichment_cache_path, cache_out)

    rows_out: list[dict] = []
    for _, r in ranked.iterrows():
        gname = str(r["gene_name"])
        sym = sym_by_gene.get(gname)
        if not sym:
            pscores = {f"pathway_{k}": np.nan for k in PATHWAY_GENE_SETS}
            pscores["pathway_count"] = 0
        else:
            pscores = dict(cache_rows.get(sym.upper(), {f"pathway_{k}": 0.0 for k in PATHWAY_GENE_SETS}))
            n_active = sum(
                1 for k in PATHWAY_GENE_SETS if float(pscores.get(f"pathway_{k}", 0) or 0) > 0
            )
            pscores["pathway_count"] = n_active
        pscores["gene_name"] = gname
        rows_out.append(pscores)

    feat = pd.DataFrame(rows_out)
    feat["pathway_names"] = feat.apply(
        lambda row: ";".join(
            [k for k in PATHWAY_GENE_SETS if float(row.get(f"pathway_{k}", 0) or 0) > 0]
        ),
        axis=1,
    )

    merge_cols = ["gene_name"] + [f"pathway_{k}" for k in PATHWAY_GENE_SETS] + ["pathway_count", "pathway_names"]
    feat = feat[[c for c in merge_cols if c in feat.columns]]
    return ranked.merge(feat, on="gene_name", how="left")


def main() -> None:
    parser = argparse.ArgumentParser(description="Add STRING enrichment–based pathway_* scores to ranked targets.")
    parser.add_argument("--no-save", action="store_true", help="Print summary only; do not write CSV.")
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.85,
        help="Delay between STRING requests (seconds). Increase if you see HTTP 429.",
    )
    args = parser.parse_args()

    config = load_config(project_root / "config" / "config.yaml")
    pr = Path(config.get("project_root", project_root))
    ranked_path = pr / config["output"]["tables_dir"] / "ranked_car_t_targets.csv"
    if not ranked_path.exists():
        print(f"Missing ranked file: {ranked_path}")
        sys.exit(1)

    ranked = pd.read_csv(ranked_path)
    print(f"Loaded {len(ranked)} targets from {ranked_path}")

    updated = add_ppi_pathway_scores(ranked, pr, sleep_s=args.sleep)

    pw = [f"pathway_{k}" for k in PATHWAY_GENE_SETS]
    print("\nPathway columns (mean / max across targets):")
    for c in pw:
        if c in updated.columns:
            s = pd.to_numeric(updated[c], errors="coerce")
            print(f"  {c}: mean={s.mean():.4f} max={s.max():.4f} nonzero={(s.fillna(0) > 0).sum()}")

    if args.no_save:
        print("\n--no-save: skipped writing ranked_car_t_targets.csv")
        return

    backup = ranked_path.with_suffix(".csv.backup_ppi_pathway")
    ranked.to_csv(backup, index=False)
    print(f"\nBackup previous table: {backup}")

    updated.to_csv(ranked_path, index=False)
    print(f"Wrote {ranked_path} with STRING-derived pathway_* columns.")


if __name__ == "__main__":
    main()
