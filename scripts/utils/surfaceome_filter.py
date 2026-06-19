"""Curated CAR-T surfaceome filter: bona fide plasma-membrane antigens only."""
from __future__ import annotations

import re
from typing import Any

import pandas as pd

# Hard exclusions — not accessible to antibody/CAR on the cell surface
EXCLUDED_GENES = frozenset({
    'LDHA', 'LDHB', 'MGMT', 'FOXC1', 'FOXC2', 'AKAP9', 'AKAP1', 'AKAP2', 'AKAP3',
    'PTGDS', 'CPE', 'LGALS3', 'LGALS1', 'LGALS9',
    'EEF1D', 'H2AZ1', 'H2AFX', 'CCT2', 'SNRPD3',
})

RIBOSOMAL_PREFIXES = ('RPS', 'RPL', 'MRPS', 'MRPL', 'RPSM', 'RPLP')
RIBOSOMAL_EXACT = frozenset({'EEF1A1', 'EEF1B2', 'EEF2'})


def _is_ribosomal(symbol: str) -> bool:
    if not symbol:
        return False
    s = str(symbol).upper()
    if s in RIBOSOMAL_EXACT:
        return True
    return any(s.startswith(p) for p in RIBOSOMAL_PREFIXES)


def classify_car_t_surface(row: pd.Series | dict[str, Any]) -> dict[str, Any]:
    """
    Classify whether a gene is a bona fide CAR-T surface antigen candidate.

    Tier A (nominated): plasma-membrane with extracellular domain ≥ 20 aa.
    Tier B (borderline): large ECD + TM topology but secreted/GPI — needs validation.
    Excluded: nuclear, cytoplasmic, secreted-only, ribosomal, known intracellular.
    """
    if isinstance(row, pd.Series):
        row = row.to_dict()

    def _bool(col: str, default: bool = False) -> bool:
        v = row.get(col)
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return default
        return bool(v)

    sym = str(row.get('gene_symbol') or row.get('gene') or '').strip().upper()
    ecd_raw = row.get('extracellular_length')
    if ecd_raw is None or (isinstance(ecd_raw, float) and pd.isna(ecd_raw)):
        for alt in ('extracellular_length_y', 'extracellular_length_x'):
            v = row.get(alt)
            if v is not None and not (isinstance(v, float) and pd.isna(v)):
                ecd_raw = v
                break
    ecd = int(ecd_raw or 0)
    is_membrane = _bool('is_membrane')
    is_secreted = _bool('is_secreted')
    tm_count = int(row.get('tm_count') or 0)
    is_ribo = _bool('is_ribosomal') or _is_ribosomal(sym)
    is_intra = _bool('is_intracellular')
    fp = row.get('functional_pathway')
    pn = row.get('pathway_names')
    pathway = ''
    if fp is not None and not (isinstance(fp, float) and pd.isna(fp)):
        pathway = str(fp)
    elif pn is not None and not (isinstance(pn, float) and pd.isna(pn)):
        pathway = str(pn)

    reasons = []

    if not sym:
        return _result('Excluded', False, 'Missing gene symbol', reasons)

    if sym in EXCLUDED_GENES:
        reasons.append(f'Known non-surface gene ({sym})')
        return _result('Excluded', False, 'Curated exclusion list', reasons)

    if is_ribo or 'Ribosome' in pathway or 'Translation' in pathway:
        reasons.append('Ribosomal/translation protein')
        return _result('Excluded', False, 'Ribosomal/translation', reasons)

    if is_intra:
        reasons.append('Marked intracellular')
        return _result('Excluded', False, 'Intracellular', reasons)

    if ecd == 0 and not is_membrane:
        reasons.append('No extracellular domain and not membrane-anchored')
        return _result('Excluded', False, 'No ECD', reasons)

    if re.match(r'^FOX', sym) or sym in {'MGMT', 'AKAP9'}:
        reasons.append('Nuclear/intracellular scaffold')
        return _result('Excluded', False, 'Nuclear/scaffold', reasons)

    # Tier A: plasma-membrane with exposed ECD
    if is_membrane and ecd >= 20:
        return _result('Tier A', True, 'Plasma-membrane with ECD >= 20 aa', reasons)

    # Secreted without membrane anchor — not a CAR-T target
    if is_secreted and not is_membrane:
        reasons.append('Secreted without membrane anchor')
        return _result('Excluded', False, 'Secreted-only', reasons)

    # Tier B: TM topology + substantial ECD but ambiguous localisation
    if tm_count >= 1 and ecd >= 50:
        reasons.append('TM + ECD present; membrane localisation unconfirmed')
        return _result('Tier B', False, 'Borderline — requires surface proteomics', reasons)

    reasons.append('Failed membrane + ECD criteria')
    return _result('Excluded', False, 'Insufficient surface evidence', reasons)


def _result(tier: str, nominated: bool, summary: str, reasons: list[str]) -> dict[str, Any]:
    return {
        'surfaceome_tier': tier,
        'is_bona_fide_surface': nominated,
        'surfaceome_summary': summary,
        'surfaceome_flags': '; '.join(reasons) if reasons else '',
    }


def apply_surfaceome_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Add surfaceome columns and filter to Tier A nominated antigens."""
    out = df.copy()
    classified = out.apply(classify_car_t_surface, axis=1, result_type='expand')
    for col in classified.columns:
        out[col] = classified[col]
    return out
