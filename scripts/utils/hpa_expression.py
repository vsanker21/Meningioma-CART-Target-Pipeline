"""Human Protein Atlas protein-level cross-reference for CAR-T safety."""
from __future__ import annotations

import json
import time
from typing import Any, Optional

import pandas as pd
import requests

from scripts.utils.gene_id import ensembl_base_id, resolve_ensembl_id
from scripts.utils.gtex_expression import _tpm_tier

HPA_JSON = 'https://www.proteinatlas.org/{ensembl_id}.json'

# HPA tissue protein intensity columns for CAR-T-relevant organs
HPA_TISSUE_INTENSITY_KEYS = [
    'Tissue Protein - cerebral cortex [Intensity]',
    'Tissue Protein - liver [Intensity]',
    'Tissue Protein - kidney [Intensity]',
    'Tissue Protein - lung [Intensity]',
    'Tissue Protein - heart muscle [Intensity]',
    'Tissue Protein - spleen [Intensity]',
    'Tissue Protein - bone marrow [Intensity]',
    'Tissue Protein - colon [Intensity]',
]


def _max_from_dict(val: Any) -> float:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return float('nan')
    if isinstance(val, dict):
        nums = []
        for v in val.values():
            try:
                nums.append(float(v))
            except (TypeError, ValueError):
                continue
        return max(nums) if nums else float('nan')
    try:
        return float(val)
    except (TypeError, ValueError):
        return float('nan')


def _distribution_tier(distribution: Optional[str]) -> float:
    d = (distribution or '').lower()
    if 'detected in all' in d:
        return 0.10
    if 'detected in many' in d:
        return 0.35
    if 'detected in some' in d:
        return 0.55
    if 'detected in single' in d:
        return 0.75
    if 'not detected' in d:
        return 0.90
    return 0.50


def _blood_conc_tier(pg_per_l: float) -> float:
    if pd.isna(pg_per_l):
        return float('nan')
    v = float(pg_per_l)
    if v < 1_000:
        return 0.95
    if v < 10_000:
        return 0.80
    if v < 100_000:
        return 0.55
    if v < 1_000_000:
        return 0.30
    return 0.05


def _plasma_membrane_score(subcellular: Any) -> float:
    locs: list[str] = []
    if isinstance(subcellular, list):
        locs = [str(x) for x in subcellular]
    elif isinstance(subcellular, str):
        locs = [subcellular]
    text = ' '.join(locs).lower()
    if 'plasma membrane' in text:
        return 1.0
    if 'cell membrane' in text or 'membrane' in text:
        return 0.6
    return 0.15


def hpa_protein_safety_score(
    protein_tissue_distribution: Optional[str],
    blood_ms_pg_l: float,
    blood_cell_max_ntpm: float,
    subcellular_main: Any,
    protein_tissue_max_intensity: float,
) -> float:
    """
    Protein-level safety (0-1, higher = safer) from HPA IHC/MS evidence.
    Penalises ubiquitous tissue protein, plasma abundance, and blood-cell RNA.
    """
    components = []
    weights = []

    dist = _distribution_tier(protein_tissue_distribution)
    components.append(dist)
    weights.append(0.30)

    bc = _blood_conc_tier(blood_ms_pg_l)
    if pd.notna(bc):
        components.append(bc)
        weights.append(0.25)

    bl = _tpm_tier(blood_cell_max_ntpm)
    if pd.notna(bl):
        components.append(bl)
        weights.append(0.20)

    mem = _plasma_membrane_score(subcellular_main)
    components.append(mem)
    weights.append(0.15)

    # High protein intensity in any assayed tissue (relative scale)
    if pd.notna(protein_tissue_max_intensity):
        if protein_tissue_max_intensity > 1e8:
            int_score = 0.10
        elif protein_tissue_max_intensity > 1e7:
            int_score = 0.30
        elif protein_tissue_max_intensity > 1e6:
            int_score = 0.55
        else:
            int_score = 0.75
        components.append(int_score)
        weights.append(0.10)

    total_w = sum(weights)
    score = sum(c * w for c, w in zip(components, weights)) / total_w
    return round(min(max(score, 0.0), 1.0), 3)


def fetch_hpa_for_symbol(
    gene_symbol: str,
    gencode_id: Optional[str] = None,
    session: Optional[requests.Session] = None,
) -> dict:
    """Fetch HPA JSON entry and extract protein-level safety fields."""
    client = session or requests.Session()
    out: dict = {
        'gene_symbol': gene_symbol,
        'hpa_ensembl_id': None,
        'hpa_mapping_ok': False,
        'hpa_data_ok': False,
        'hpa_subcellular_main': None,
        'hpa_plasma_membrane_confirmed': False,
        'hpa_protein_tissue_distribution': None,
        'hpa_protein_tissue_specificity': None,
        'hpa_protein_tissue_max_intensity': float('nan'),
        'hpa_blood_ms_pg_l': float('nan'),
        'hpa_rna_blood_cell_max_ntpm': float('nan'),
        'hpa_rna_blood_cell_specificity': None,
        'hpa_protein_safety_score': float('nan'),
        'hpa_top_tissues_json': None,
    }

    gid = gencode_id or resolve_ensembl_id(gene_symbol, client)
    base = ensembl_base_id(gid)
    if not base:
        return out
    out['hpa_ensembl_id'] = base

    try:
        r = client.get(HPA_JSON.format(ensembl_id=base), timeout=30)
        if r.status_code != 200:
            return out
        out['hpa_mapping_ok'] = True
        data = r.json()
        out['hpa_data_ok'] = True

        sub = data.get('Subcellular main location') or data.get('Subcellular location')
        out['hpa_subcellular_main'] = json.dumps(sub) if isinstance(sub, (list, dict)) else str(sub)
        out['hpa_plasma_membrane_confirmed'] = _plasma_membrane_score(sub) >= 1.0

        out['hpa_protein_tissue_distribution'] = data.get('Protein tissue distribution')
        out['hpa_protein_tissue_specificity'] = data.get('Protein tissue specificity')
        out['hpa_protein_tissue_max_intensity'] = _max_from_dict(
            data.get('Protein tissue specific Intensity')
        )
        out['hpa_rna_blood_cell_max_ntpm'] = _max_from_dict(
            data.get('RNA blood cell specific nTPM')
        )
        out['hpa_rna_blood_cell_specificity'] = data.get('RNA blood cell specificity')

        ms = data.get('Blood concentration - Conc. blood MS [pg/L]')
        try:
            out['hpa_blood_ms_pg_l'] = float(ms) if ms not in (None, '', 'None') else float('nan')
        except (TypeError, ValueError):
            out['hpa_blood_ms_pg_l'] = float('nan')

        tissue_intensities = {}
        for key in HPA_TISSUE_INTENSITY_KEYS:
            if key in data and data[key] not in (None, '', 'None'):
                short = key.replace('Tissue Protein - ', '').replace(' [Intensity]', '')
                try:
                    tissue_intensities[short] = float(data[key])
                except (TypeError, ValueError):
                    pass
        if tissue_intensities:
            out['hpa_top_tissues_json'] = json.dumps(
                sorted(tissue_intensities.items(), key=lambda x: x[1], reverse=True)[:5]
            )
            out['hpa_protein_tissue_max_intensity'] = max(tissue_intensities.values())

        out['hpa_protein_safety_score'] = hpa_protein_safety_score(
            out['hpa_protein_tissue_distribution'],
            out['hpa_blood_ms_pg_l'],
            out['hpa_rna_blood_cell_max_ntpm'],
            sub,
            out['hpa_protein_tissue_max_intensity'],
        )
    except Exception:
        pass
    return out


def fetch_hpa_batch(
    gene_symbols: list[str],
    gencode_map: Optional[dict[str, str]] = None,
    pause_s: float = 0.12,
) -> pd.DataFrame:
    """Fetch HPA data for a list of gene symbols."""
    session = requests.Session()
    gencode_map = gencode_map or {}
    rows = []
    for sym in gene_symbols:
        if not sym or pd.isna(sym):
            continue
        rows.append(fetch_hpa_for_symbol(str(sym).strip(), gencode_map.get(str(sym).strip()), session))
        time.sleep(pause_s)
    return pd.DataFrame(rows)


def combined_safety_score(gtex_safety: float, hpa_safety: float) -> float:
    """Blend GTEx transcriptomic and HPA protein-level safety (CAR-T systemic risk)."""
    if pd.isna(gtex_safety) and pd.isna(hpa_safety):
        return float('nan')
    if pd.isna(hpa_safety):
        return round(float(gtex_safety), 3)
    if pd.isna(gtex_safety):
        return round(float(hpa_safety), 3)
    # Conservative: weight protein evidence heavily for systemic CAR-T
    return round(0.50 * float(gtex_safety) + 0.50 * float(hpa_safety), 3)
