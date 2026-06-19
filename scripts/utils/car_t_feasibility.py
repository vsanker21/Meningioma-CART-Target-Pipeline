"""CAR-T feasibility gates: safety x coverage profile for solid-tumor targets."""
from __future__ import annotations

import pandas as pd

from scripts.utils.membrane_topology import POOR_TRACTABILITY_CLASSES

# Solid-tumor CAR-T: on-target/off-tumour toxicity is often dominant
CORRECTED_WEIGHTS = {
    'expression_norm': 0.25,
    'literature_norm': 0.10,
    'ecd_accessibility_norm': 0.15,
    'safety_norm': 0.50,
}

# Minimum thresholds for a *favorable* (not merely least-bad) profile
FAVORABLE_MIN_SAFETY = 0.55
FAVORABLE_MIN_CLONALITY = 50.0
FAVORABLE_MIN_SAFETY_X_COVERAGE = 0.30

SYSTEMIC_SAFETY_DISQUALIFY = 0.35
LOW_COVERAGE_DISQUALIFY = 25.0


def is_ubiquitous_normal_tissue(hpa_distribution: object) -> bool:
    d = str(hpa_distribution or '').lower()
    return 'detected in all' in d


def safety_x_coverage(safety: float, clonality_pct: float) -> float:
    if pd.isna(safety) or pd.isna(clonality_pct):
        return float('nan')
    return round(float(safety) * float(clonality_pct) / 100.0, 4)


def is_favorable_car_t_profile(
    safety: float,
    clonality_pct: float,
    hpa_distribution: object,
) -> bool:
    if is_ubiquitous_normal_tissue(hpa_distribution):
        return False
    if pd.isna(safety) or pd.isna(clonality_pct):
        return False
    sxc = safety_x_coverage(safety, clonality_pct)
    return (
        float(safety) >= FAVORABLE_MIN_SAFETY
        and float(clonality_pct) >= FAVORABLE_MIN_CLONALITY
        and sxc >= FAVORABLE_MIN_SAFETY_X_COVERAGE
    )


def assign_car_t_feasibility(row: pd.Series) -> str:
    """Assign per-target CAR-T feasibility label (honest, not promotional)."""
    if not row.get('is_bona_fide_surface', False):
        return 'Excluded (non-surface)'

    hpa_dist = row.get('hpa_protein_tissue_distribution')
    safety = row.get('safety_score_corrected')
    clon = row.get('clonality')
    topo_class = row.get('membrane_topology_class')
    tractable = row.get('antibody_tractable')

    if is_ubiquitous_normal_tissue(hpa_dist):
        return 'Filtered (ubiquitous normal-tissue protein)'

    if pd.notna(clon) and float(clon) < LOW_COVERAGE_DISQUALIFY:
        return 'Filtered (low tumour coverage)'

    if pd.isna(safety):
        return 'Filtered (insufficient safety data)'

    if float(safety) < SYSTEMIC_SAFETY_DISQUALIFY:
        return 'Filtered (systemic on-target risk)'

    if topo_class in POOR_TRACTABILITY_CLASSES or tractable is False:
        if topo_class == 'multi_pass_transporter':
            return 'Filtered (multi-pass transporter topology)'
        if topo_class == 'tail_anchored_SNARE':
            return 'Filtered (tail-anchored / minimal surface exposure)'
        if topo_class == 'multi_pass_small_loops':
            return 'Filtered (multi-pass small extracellular loops)'
        return 'Filtered (poor antibody topology)'

    if is_favorable_car_t_profile(safety, clon, hpa_dist):
        return 'Favorable profile (meets stringent thresholds)'

    return 'Antibody-tractable experimental priority'


def assign_study_conclusion(shortlist: pd.DataFrame) -> str:
    """Study-level headline conclusion from Tier A safety x coverage x topology."""
    if shortlist.empty:
        return 'No Tier A surface antigens available for assessment.'
    favorable = sum(
        is_favorable_car_t_profile(
            r.get('safety_score_corrected'),
            r.get('clonality'),
            r.get('hpa_protein_tissue_distribution'),
        )
        for _, r in shortlist.iterrows()
    )
    tractable = shortlist[shortlist.get('antibody_tractable', False) == True]  # noqa: E712
    if favorable == 0:
        if tractable.empty:
            return (
                'No Tier A antigen meets stringent single-antigen criteria (safety >= 0.55, '
                'clonality >= 50%, safety x coverage >= 0.30), and membrane-topology filtering '
                'identifies no antibody-tractable target with a favorable safety x coverage profile; '
                'bispecific and logic-gated strategies are warranted.'
            )
        best = tractable.sort_values('safety_x_coverage', ascending=False).iloc[0]
        sym = best.get('gene_symbol', '')
        sxc = best.get('safety_x_coverage', float('nan'))
        safety = best.get('safety_score_corrected', float('nan'))
        return (
            f'After topology filtering, {sym} is the only antibody-tractable Tier A nominee '
            f'(safety x coverage {sxc:.3f}, combined safety {safety:.2f}) but remains '
            f'liability-laden under stringent thresholds; bispecific/logic-gated approaches '
            f'are warranted.'
        )
    return f'{favorable} Tier A candidate(s) meet stringent favorable safety x coverage thresholds.'


def gated_score_definition() -> str:
    """Plain-language definition of corrected_validation_score for the manuscript."""
    return (
        'Relative gated rank score (0-1): within Tier A survivors passing safety/clonality/ubiquity '
        'and antibody-topology gates, each dimension is min-max normalised across the cohort, then '
        'combined as 50% safety + 25% expression + 10% literature + 15% ECD accessibility. '
        'It is a relative rank index, not an absolute feasibility probability; '
        'safety x coverage should be reported alongside it.'
    )
