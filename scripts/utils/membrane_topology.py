"""
Membrane topology classification for CAR-T antibody tractability.

CAR-T surface targeting requires an accessible extracellular epitope. Single-pass
type I/II receptors and GPI-anchored proteins are tractable; multi-pass
transporters (small luminal loops) and tail-anchored SNAREs are poor targets.
"""
from __future__ import annotations

import re
from typing import Any

import pandas as pd

# Curated poor-tractability families (reviewer-facing CAR-T biology)
MULTIPASS_TRANSPORTER_PREFIXES = ('SLC', 'ABC', 'AQP', 'KCN', 'SCNN', 'GRM', 'GPR')
TAIL_ANCHORED_PREFIXES = ('VAMP', 'YKT', 'SNAP', 'STX', 'SYT')
TAIL_ANCHORED_EXACT = frozenset({'VAMP5', 'VAMP7', 'VAMP8'})

TRACTABLE_CLASSES = frozenset({
    'type_I_receptor',
    'type_II_receptor',
    'GPI_anchored',
})

POOR_TRACTABILITY_CLASSES = frozenset({
    'multi_pass_transporter',
    'tail_anchored_SNARE',
    'multi_pass_small_loops',
})


def max_ecd_loop_length(ecd_ranges_str: object) -> int:
    """Longest contiguous extracellular segment (aa), not summed loop length."""
    if ecd_ranges_str is None or (isinstance(ecd_ranges_str, float) and pd.isna(ecd_ranges_str)):
        return 0
    best = 0
    for part in str(ecd_ranges_str).split(';'):
        part = part.strip()
        if '-' not in part:
            continue
        try:
            start_s, end_s = part.split('-', 1)
            start, end = int(start_s), int(end_s)
            best = max(best, end - start + 1)
        except ValueError:
            continue
    return best


def _get(row: dict[str, Any], col: str, default=None):
    v = row.get(col)
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return default
    return v


def _effective_tm_count(tm_count: int, ecd_ranges_str: object, max_loop: int, has_signal: bool) -> int:
    """
    Correct tm_count when conflated with hpa_transmembrane_score (many genes show TM=7).
    Single-pass receptors with large contiguous ECDs are reassigned to TM=1.
    """
    n_loops = len([p for p in str(ecd_ranges_str or '').split(';') if '-' in p])
    if tm_count >= 4 and has_signal and max_loop >= 100 and n_loops <= 2:
        return 1
    if tm_count >= 4 and max_loop >= 200 and n_loops <= 2:
        return 1
    if n_loops >= 3:
        return max(tm_count, n_loops)
    return tm_count if tm_count > 0 else 1


def classify_membrane_topology(row: pd.Series | dict[str, Any]) -> dict[str, Any]:
    """
    Classify membrane topology for antibody/CAR tractability.

    Returns topology_class, antibody_tractable, max_ecd_loop_aa, topology_rationale.
    """
    if isinstance(row, pd.Series):
        row = row.to_dict()

    sym = str(_get(row, 'gene_symbol', '') or '').upper().strip()
    protein = str(_get(row, 'protein_name', '') or '').lower()
    tm_raw = int(_get(row, 'tm_count', 0) or 0)
    has_signal = bool(_get(row, 'has_signal_peptide', False))
    is_membrane = bool(_get(row, 'is_membrane', False))
    ecd_total = int(_get(row, 'extracellular_length', 0) or 0)
    intra = int(_get(row, 'intracellular_length', 0) or 0)
    ecd_ranges = _get(row, 'ecd_residue_ranges_str', '')
    max_loop = max_ecd_loop_length(ecd_ranges)
    if max_loop == 0 and ecd_total > 0:
        max_loop = ecd_total  # single contiguous ECD
    tm_count = _effective_tm_count(tm_raw, ecd_ranges, max_loop, has_signal)

    # --- poor tractability (check first) ---
    if sym in TAIL_ANCHORED_EXACT or any(sym.startswith(p) for p in TAIL_ANCHORED_PREFIXES):
        return _pack(
            'tail_anchored_SNARE', False, max_loop,
            f'{sym}: tail-anchored vesicular SNARE; ECD {ecd_total} aa with minimal surface exposure',
        )

    # Type I / II single-pass — before SLC family and TM-count heuristics
    if tm_count == 1 and has_signal and max_loop >= 100:
        return _pack(
            'type_I_receptor', True, max_loop,
            f'{sym}: single-pass type I receptor; contiguous ECD {max_loop} aa',
        )
    if tm_count == 1 and max_loop >= 200:
        return _pack(
            'type_I_receptor', True, max_loop,
            f'{sym}: single-pass receptor; contiguous ECD {max_loop} aa',
        )
    if tm_count == 1 and not has_signal and max_loop >= 100:
        return _pack(
            'type_II_receptor', True, max_loop,
            f'{sym}: single-pass type II; extracellular domain {max_loop} aa',
        )

    if any(sym.startswith(p) for p in MULTIPASS_TRANSPORTER_PREFIXES) or 'transporter' in protein:
        return _pack(
            'multi_pass_transporter', False, max_loop,
            f'{sym}: multi-pass transporter (TM={tm_count}); largest extracellular loop {max_loop} aa '
            f'(sum ECD {ecd_total} aa across small loops, not one accessible domain)',
        )

    if tm_count >= 4:
        return _pack(
            'multi_pass_transporter', False, max_loop,
            f'{sym}: {tm_count} transmembrane helices; multi-pass topology with loops <= {max_loop} aa',
        )

    if tm_count >= 2 and max_loop < 80:
        return _pack(
            'multi_pass_small_loops', False, max_loop,
            f'{sym}: multi-pass protein; largest extracellular loop {max_loop} aa (< 80 aa threshold)',
        )

    # tail-anchored heuristic: single TM, tiny ECD, large cytosolic domain
    if tm_count <= 1 and ecd_total < 50 and intra >= 50 and not has_signal:
        return _pack(
            'tail_anchored_SNARE', False, max_loop,
            f'{sym}: tail-anchored topology (ECD {ecd_total} aa, intracellular {intra} aa)',
        )

    # GPI-anchored (no TM or TM=0 with substantial ECD, secreted path)
    if tm_count == 0 and ecd_total >= 50 and bool(_get(row, 'is_secreted', False)):
        return _pack(
            'GPI_anchored', True, max_loop,
            f'{sym}: GPI-anchored / secreted membrane protein; ECD {ecd_total} aa',
        )

    if tm_count == 1 and max_loop >= 80 and is_membrane:
        return _pack(
            'type_I_receptor', True, max_loop,
            f'{sym}: single-pass; largest ECD loop {max_loop} aa',
        )

    return _pack(
        'ambiguous', False, max_loop,
        f'{sym}: ambiguous topology (TM={tm_count}, max loop {max_loop} aa); requires structural validation',
    )


def _pack(topology_class: str, tractable: bool, max_loop: int, rationale: str) -> dict[str, Any]:
    return {
        'membrane_topology_class': topology_class,
        'antibody_tractable': tractable,
        'max_ecd_loop_aa': max_loop,
        'topology_rationale': rationale,
    }


def apply_topology_classification(df: pd.DataFrame) -> pd.DataFrame:
    """Add membrane topology columns to a targets dataframe."""
    out = df.copy()
    classified = out.apply(classify_membrane_topology, axis=1, result_type='expand')
    for col in classified.columns:
        out[col] = classified[col]
    return out
