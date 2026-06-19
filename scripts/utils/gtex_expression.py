"""GTEx v8 expression lookup via GTEx Portal API with versioned GENCODE IDs."""
from __future__ import annotations

import json
import time
from typing import Optional

import pandas as pd
import requests

from scripts.utils.gene_id import resolve_ensembl_id

GTEX_MEDIAN = 'https://gtexportal.org/api/v2/expression/medianGeneExpression'
BRAIN_PREFIX = 'Brain_'

# CAR-T-relevant normal tissues (systemic on-target/off-tumour risk)
CRITICAL_TISSUES = [
    'Whole_Blood',
    'Liver',
    'Lung',
    'Kidney_Cortex',
    'Heart_Left_Ventricle',
    'Spleen',
    'Pancreas',
    'Muscle_Skeletal',
    'Skin_Sun_Exposed_Lower_leg',
    'Small_Intestine_Terminal_Ileum',
    'Colon_Transverse',
    'Adipose_Subcutaneous',
]


def _get_gencode_id(gene_symbol: str, session: requests.Session) -> Optional[str]:
    return resolve_ensembl_id(gene_symbol, session)


def _median_expression(gencode_id: str, session: requests.Session) -> list[dict]:
    r = session.get(
        GTEX_MEDIAN,
        params={'gencodeId': gencode_id, 'datasetId': 'gtex_v8'},
        timeout=30,
    )
    r.raise_for_status()
    return r.json().get('data', [])


def _tpm_tier(tpm: float) -> float:
    """Convert TPM to safety component (0-1, higher = safer)."""
    if pd.isna(tpm):
        return float('nan')
    t = float(tpm)
    if t < 0.5:
        return 0.95
    if t < 5:
        return 0.80
    if t < 50:
        return 0.55
    if t < 500:
        return 0.25
    return 0.05


def fetch_gtex_for_symbol(gene_symbol: str, session: Optional[requests.Session] = None) -> dict:
    """Return brain, peripheral, and critical-tissue median TPM for a gene symbol."""
    client = session or requests.Session()
    out: dict = {
        'gene_symbol': gene_symbol,
        'gencode_id': None,
        'gtex_brain_max_tpm': float('nan'),
        'gtex_brain_mean_tpm': float('nan'),
        'gtex_peripheral_max_tpm': float('nan'),
        'gtex_max_all_tissues_tpm': float('nan'),
        'gtex_critical_max_tpm': float('nan'),
        'gtex_mapping_ok': False,
        'gtex_data_ok': False,
        'gtex_top_tissues_json': None,
    }
    for tissue in CRITICAL_TISSUES:
        out[f'gtex_{tissue.lower()}_tpm'] = float('nan')

    try:
        gencode = _get_gencode_id(gene_symbol, client)
        if not gencode:
            return out
        out['gencode_id'] = gencode
        out['gtex_mapping_ok'] = True

        rows = _median_expression(gencode, client)
        if not rows:
            return out
        out['gtex_data_ok'] = True

        all_tpms = [float(x.get('median', 0) or 0) for x in rows]
        out['gtex_max_all_tissues_tpm'] = max(all_tpms) if all_tpms else float('nan')

        brain = [x for x in rows if str(x.get('tissueSiteDetailId', '')).startswith(BRAIN_PREFIX)]
        peripheral = [x for x in rows if not str(x.get('tissueSiteDetailId', '')).startswith(BRAIN_PREFIX)]
        if brain:
            vals = [float(x.get('median', 0) or 0) for x in brain]
            out['gtex_brain_max_tpm'] = max(vals)
            out['gtex_brain_mean_tpm'] = sum(vals) / len(vals)
        if peripheral:
            pvals = [float(x.get('median', 0) or 0) for x in peripheral]
            out['gtex_peripheral_max_tpm'] = max(pvals)

        critical_tpms = []
        for tissue in CRITICAL_TISSUES:
            match = [x for x in rows if x.get('tissueSiteDetailId') == tissue]
            if match:
                val = float(match[0].get('median', 0) or 0)
                out[f'gtex_{tissue.lower()}_tpm'] = val
                critical_tpms.append(val)
        if critical_tpms:
            out['gtex_critical_max_tpm'] = max(critical_tpms)

        # Top 5 tissues by TPM for annotation
        sorted_rows = sorted(rows, key=lambda x: float(x.get('median', 0) or 0), reverse=True)[:5]
        out['gtex_top_tissues_json'] = json.dumps([
            {'tissue': x.get('tissueSiteDetailId'), 'tpm': float(x.get('median', 0) or 0)}
            for x in sorted_rows
        ])
    except Exception:
        pass
    return out


def fetch_gtex_batch(gene_symbols: list[str], pause_s: float = 0.15) -> pd.DataFrame:
    """Fetch GTEx medians for a list of gene symbols."""
    session = requests.Session()
    rows = []
    for sym in gene_symbols:
        if not sym or pd.isna(sym):
            continue
        rows.append(fetch_gtex_for_symbol(str(sym).strip(), session))
        time.sleep(pause_s)
    return pd.DataFrame(rows)


def whole_body_safety_score(
    brain_max_tpm: float,
    peripheral_max_tpm: float,
    critical_max_tpm: float,
    tumor_clonality: float = 0.0,
) -> float:
    """
    Systemic CAR-T safety score (0-1, higher = safer).
    Weights peripheral/critical tissues 70%, brain 30% — CAR-T is systemic.
    """
    if pd.isna(brain_max_tpm) and pd.isna(peripheral_max_tpm):
        return float('nan')

    brain_comp = _tpm_tier(brain_max_tpm if pd.notna(brain_max_tpm) else 0.0)
    peripheral_tpm = critical_max_tpm if pd.notna(critical_max_tpm) else peripheral_max_tpm
    peripheral_comp = _tpm_tier(peripheral_tpm if pd.notna(peripheral_tpm) else float('nan'))

    if pd.isna(peripheral_comp):
        base = brain_comp
    else:
        base = 0.30 * brain_comp + 0.70 * peripheral_comp

    if tumor_clonality < 30:
        base *= 0.85
    elif tumor_clonality < 50:
        base *= 0.92
    return round(min(max(base, 0.0), 1.0), 3)


def therapeutic_index(tumor_pct: float, reference_tpm: float) -> float:
    """Finite therapeutic index vs a reference normal tissue TPM."""
    if pd.isna(reference_tpm) or pd.isna(tumor_pct):
        return float('nan')
    return round(float(tumor_pct) / (float(reference_tpm) + 0.1), 4)


# Backward-compatible alias
def graded_safety_score(brain_max_tpm: float, tumor_clonality: float = 0.0) -> float:
    return whole_body_safety_score(brain_max_tpm, brain_max_tpm, brain_max_tpm, tumor_clonality)
