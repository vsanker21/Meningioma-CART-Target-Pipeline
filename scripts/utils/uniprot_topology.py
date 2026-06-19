"""
Shared UniProt topology parsing for ECD length and domain features.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import requests

UNIPROT_SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"
UNIPROT_ENTRY_URL = "https://rest.uniprot.org/uniprotkb"


def _parse_location(location: Dict[str, Any]) -> Tuple[int, int]:
    start = location.get("start", {})
    end = location.get("end", {})
    s = int(start.get("value", 0) or 0)
    e = int(end.get("value", 0) or 0)
    return s, e


def _region_length(start: int, end: int) -> int:
    if start <= 0 or end <= 0 or end < start:
        return 0
    return end - start + 1


def _subcellular_flags(comments: List[Dict[str, Any]]) -> Dict[str, bool]:
    flags = {
        "is_secreted": False,
        "is_membrane": False,
        "is_nuclear": False,
        "is_cytoplasmic": False,
    }
    for comment in comments:
        if comment.get("commentType") != "SUBCELLULAR LOCATION":
            continue
        for entry in comment.get("subcellularLocations", []):
            loc = entry.get("location", {}).get("value", "").lower()
            if "secreted" in loc:
                flags["is_secreted"] = True
            if "cell membrane" in loc or loc == "membrane":
                flags["is_membrane"] = True
            if "nucleus" in loc:
                flags["is_nuclear"] = True
            if "cytoplasm" in loc:
                flags["is_cytoplasmic"] = True
    return flags


def _score_uniprot_result(result: Dict[str, Any]) -> int:
    score = 0
    if result.get("entryType") == "UniProtKB reviewed (Swiss-Prot)":
        score += 100
    seq_len = result.get("sequence", {}).get("length", 0)
    if seq_len >= 100:
        score += 20
    features = result.get("features", [])
    topo = [f for f in features if f.get("type") == "Topological domain"]
    tm = [f for f in features if f.get("type") == "Transmembrane region"]
    signal = [f for f in features if f.get("type") in ("Signal", "Signal peptide")]
    score += len(topo) * 5
    score += len(tm) * 3
    score += len(signal) * 2
    # Prefer canonical accessions without fragment markers
    acc = result.get("primaryAccession", "")
    if acc and not acc.startswith("X"):
        score += 5
    return score


def get_uniprot_id_from_gene_symbol(
    gene_symbol: str,
    session: Optional[requests.Session] = None,
) -> Optional[str]:
    """Return the best-matching reviewed UniProt accession for a gene symbol."""
    client = session or requests
    queries = [
        f"gene_exact:{gene_symbol} AND organism_id:9606 AND reviewed:true",
        f"gene:{gene_symbol} AND organism_id:9606 AND reviewed:true",
        f"gene_exact:{gene_symbol} AND organism_id:9606",
        f"gene:{gene_symbol} AND organism_id:9606",
    ]
    best_acc: Optional[str] = None
    best_score = -1

    for query in queries:
        params = {
            "query": query,
            "format": "json",
            "size": 10,
        }
        try:
            response = client.get(UNIPROT_SEARCH_URL, params=params, timeout=20)
            response.raise_for_status()
            data = response.json()
        except Exception:
            continue

        for result in data.get("results", []):
            score = _score_uniprot_result(result)
            acc = result.get("primaryAccession")
            if acc and score > best_score:
                best_score = score
                best_acc = acc

        if best_acc and best_score >= 100:
            break

    return best_acc


def fetch_uniprot_entry(
    uniprot_id: str,
    session: Optional[requests.Session] = None,
) -> Optional[Dict[str, Any]]:
    client = session or requests
    try:
        response = client.get(f"{UNIPROT_ENTRY_URL}/{uniprot_id}.json", timeout=20)
        response.raise_for_status()
        return response.json()
    except Exception:
        return None


def extract_topology_from_entry(data: Dict[str, Any]) -> Dict[str, Any]:
    """Parse UniProt JSON into ECD topology metrics."""
    sequence_length = int(data.get("sequence", {}).get("length", 0) or 0)
    features = data.get("features", [])

    signal_end = 0
    tm_regions: List[Tuple[int, int]] = []
    extracellular_regions: List[Tuple[int, int]] = []
    intracellular_regions: List[Tuple[int, int]] = []
    gpi_position: Optional[int] = None
    glycosylation_sites = 0
    disulfide_bonds = 0

    for feature in features:
        feat_type = feature.get("type", "")
        description = (feature.get("description") or "").lower()
        start, end = _parse_location(feature.get("location", {}))

        if feat_type in ("Signal", "Signal peptide"):
            signal_end = max(signal_end, end)
        elif feat_type == "Transmembrane region":
            tm_regions.append((start, end))
        elif feat_type == "Topological domain":
            if any(
                token in description
                for token in ("extracellular", "luminal", "vesicular", "lumenal")
            ):
                extracellular_regions.append((start, end))
            elif any(token in description for token in ("cytoplasmic", "intracellular")):
                intracellular_regions.append((start, end))
        elif feat_type == "Glycosylphosphatidylinositol anchor":
            gpi_position = start
        elif feat_type == "Glycosylation site":
            glycosylation_sites += 1
        elif feat_type == "Disulfide bond":
            disulfide_bonds += 1

    subcellular = _subcellular_flags(data.get("comments", []))
    extracellular_length = sum(_region_length(s, e) for s, e in extracellular_regions)
    intracellular_length = sum(_region_length(s, e) for s, e in intracellular_regions)
    ecd_residue_ranges = list(extracellular_regions)

    if extracellular_length == 0 and subcellular["is_secreted"]:
        chain_start = signal_end + 1 if signal_end else 1
        chain_end = (gpi_position - 1) if gpi_position else sequence_length
        if chain_end >= chain_start:
            extracellular_length = chain_end - chain_start + 1
            ecd_residue_ranges = [(chain_start, chain_end)]

    if extracellular_length == 0 and tm_regions:
        tm_sorted = sorted(tm_regions, key=lambda x: x[0])
        first_tm_start = tm_sorted[0][0]
        if first_tm_start > 1:
            start = signal_end + 1 if signal_end else 1
            if first_tm_start - start > 0:
                extracellular_length = first_tm_start - start
                ecd_residue_ranges = [(start, first_tm_start - 1)]

    protein_name = (
        data.get("proteinDescription", {})
        .get("recommendedName", {})
        .get("fullName", {})
        .get("value", "")
    )

    return {
        "uniprot_id": data.get("primaryAccession", ""),
        "protein_name": protein_name,
        "length": sequence_length,
        "has_signal_peptide": bool(signal_end),
        "signal_peptide_start": 1 if signal_end else None,
        "signal_peptide_end": signal_end if signal_end else None,
        "transmembrane_domains": tm_regions,
        "extracellular_domains": ecd_residue_ranges,
        "intracellular_domains": intracellular_regions,
        "extracellular_length": extracellular_length,
        "intracellular_length": intracellular_length,
        "glycosylation_sites": glycosylation_sites,
        "disulfide_bonds": disulfide_bonds,
        "is_secreted": subcellular["is_secreted"],
        "is_membrane": subcellular["is_membrane"],
        "is_nuclear": subcellular["is_nuclear"],
        "ecd_residue_ranges": ecd_residue_ranges,
        "ecd_residue_ranges_str": ";".join(f"{s}-{e}" for s, e in ecd_residue_ranges),
    }


def get_uniprot_features(
    gene_symbol: str,
    session: Optional[requests.Session] = None,
    uniprot_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Resolve gene symbol to UniProt entry and extract topology features."""
    client = session or requests
    acc = uniprot_id or get_uniprot_id_from_gene_symbol(gene_symbol, session=client)
    if not acc:
        return None
    entry = fetch_uniprot_entry(acc, session=client)
    if not entry:
        return None
    features = extract_topology_from_entry(entry)
    features["gene_symbol"] = gene_symbol
    return features


def batch_uniprot_features(
    gene_symbols: List[str],
    sleep_s: float = 0.1,
) -> List[Dict[str, Any]]:
    session = requests.Session()
    results: List[Dict[str, Any]] = []
    for gene in gene_symbols:
        feat = get_uniprot_features(gene, session=session)
        if feat:
            results.append(feat)
        else:
            results.append(
                {
                    "gene_symbol": gene,
                    "uniprot_id": None,
                    "has_signal_peptide": False,
                    "extracellular_length": 0,
                    "intracellular_length": 0,
                    "glycosylation_sites": 0,
                    "disulfide_bonds": 0,
                    "ecd_residue_ranges_str": "",
                }
            )
        if sleep_s:
            time.sleep(sleep_s)
    return results
