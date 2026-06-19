"""Resolve HGNC gene symbols to Ensembl GENCODE IDs (exact symbol match)."""
from __future__ import annotations

from typing import Optional

import requests

GTEX_SEARCH = 'https://gtexportal.org/api/v2/reference/geneSearch'


def resolve_ensembl_id(gene_symbol: str, session: Optional[requests.Session] = None) -> Optional[str]:
    """Return versioned GENCODE ID for an exact gene symbol match."""
    if not gene_symbol or str(gene_symbol).strip() == '':
        return None
    client = session or requests.Session()
    sym = str(gene_symbol).strip().upper()
    try:
        r = client.get(GTEX_SEARCH, params={'geneId': sym}, timeout=30)
        r.raise_for_status()
        for row in r.json().get('data', []):
            if str(row.get('geneSymbol', '')).upper() == sym:
                return row.get('gencodeId')
    except Exception:
        return None
    return None


def ensembl_base_id(gencode_id: Optional[str]) -> Optional[str]:
    """Strip GENCODE version suffix: ENSG00000010278.12 -> ENSG00000010278."""
    if not gencode_id or str(gencode_id) == 'nan':
        return None
    return str(gencode_id).split('.')[0]
