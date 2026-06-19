"""
Scientific validity corrections (reviewer-driven).

1. Curated surfaceome filter — bona fide plasma-membrane antigens only
2. GTEx safety via Portal API (versioned GENCODE IDs)
3. Collapsed validation score (expression, literature, ECD accessibility, safety)
4. Conformation-only structural tier (HADDOCK removed from ranking)
5. Corrected cell-count metadata
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from scripts.utils.config_loader import load_config
from scripts.utils.gtex_expression import (
    fetch_gtex_batch,
    therapeutic_index,
    whole_body_safety_score,
)
from scripts.utils.car_t_feasibility import (
    CORRECTED_WEIGHTS,
    assign_car_t_feasibility,
    assign_study_conclusion,
    is_ubiquitous_normal_tissue,
    safety_x_coverage,
)
from scripts.utils.hpa_expression import combined_safety_score, fetch_hpa_batch
from scripts.utils.logger import setup_logger
from scripts.utils.membrane_topology import apply_topology_classification
from scripts.utils.surfaceome_filter import apply_surfaceome_filter

VALIDATION_DIR = project_root / 'results' / 'tables' / 'real_validation'
TABLES_DIR = project_root / 'results' / 'tables'

RAW_CELLS = 80_901
QC_CELLS = 80_220
PUBLISHED_CELLS = 57_114  # author-reported post-filter count in GEO metadata


def _norm(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors='coerce').fillna(0)
    lo, hi = s.min(), s.max()
    if hi - lo < 1e-12:
        return pd.Series(0.5, index=s.index)
    return (s - lo) / (hi - lo)


def _load_targets() -> pd.DataFrame:
    """Load the 83-gene validation cohort (not the 95-gene discovery ranking)."""
    candidates = [
        VALIDATION_DIR / 'final_comprehensive_validation_all_layers.csv',
        TABLES_DIR / 'ml_prioritized_targets.csv',
        TABLES_DIR / 'ranked_car_t_targets_pathway_annotated.csv',
        TABLES_DIR / 'ranked_car_t_targets.csv',
    ]
    for path in candidates:
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if 'gene_symbol' in df.columns and df['gene_symbol'].isin(['SLC7A2', 'LIFR', 'CD9']).sum() >= 2:
            return df
    return pd.read_csv(candidates[-1])


def _merge_conformation(df: pd.DataFrame) -> pd.DataFrame:
    conf_path = VALIDATION_DIR / 'target_conformation_assessment.csv'
    if not conf_path.exists():
        return df
    conf = pd.read_csv(conf_path)
    keep = ['gene_symbol', 'conformation_score', 'mean_ecd_plddt', 'ecd_sasa', 'docking_readiness']
    keep = [c for c in keep if c in conf.columns]
    merged = df.merge(conf[keep].drop_duplicates('gene_symbol'), on='gene_symbol', how='left', suffixes=('', '_conf'))
    # Coalesce extracellular_length if merge duplicated the column
    if 'extracellular_length_conf' in merged.columns:
        merged['extracellular_length'] = merged['extracellular_length'].combine_first(
            merged['extracellular_length_conf']
        )
        merged = merged.drop(columns=['extracellular_length_conf'])
    return merged


def _merge_literature(df: pd.DataFrame) -> pd.DataFrame:
    lit_path = VALIDATION_DIR / 'literature_mining_real_data.csv'
    if not lit_path.exists():
        return df
    lit = pd.read_csv(lit_path)
    if 'literature_evidence_score' in lit.columns:
        return df.merge(
            lit[['gene_symbol', 'literature_evidence_score']].drop_duplicates('gene_symbol'),
            on='gene_symbol', how='left', suffixes=('', '_lit'),
        )
    return df


def run_surfaceome_and_gtex(df: pd.DataFrame, logger) -> pd.DataFrame:
    df = apply_surfaceome_filter(df)
    df = apply_topology_classification(df)
    n_tractable = int(df.loc[df['is_bona_fide_surface'] == True, 'antibody_tractable'].sum())  # noqa: E712
    logger.info(f'Membrane topology gate: {n_tractable} antibody-tractable among Tier A candidates')
    symbols = df['gene_symbol'].dropna().unique().tolist()
    logger.info(f'Fetching GTEx v8 medians for {len(symbols)} genes via Portal API...')
    gtex = fetch_gtex_batch(symbols)
    out = df.merge(gtex, on='gene_symbol', how='left')

    # Positive-control validation
    controls = {'PTGDS': 100, 'APP': 1, 'CD9': 0.1, 'LDHA': 0.1}
    for gene, min_expected in controls.items():
        row = out[out['gene_symbol'] == gene]
        if row.empty:
            continue
        tpm = row.iloc[0].get('gtex_brain_max_tpm', float('nan'))
        ok = pd.notna(tpm) and float(tpm) >= min_expected
        logger.info(f'  GTEx control {gene}: brain_max={tpm} TPM — {"PASS" if ok else "FAIL"}')

    clon = pd.to_numeric(out.get('clonality', out.get('meningioma_pct_expressed', 0)), errors='coerce')
    out['gtex_safety_score'] = [
        whole_body_safety_score(b, p, cr, c)
        for b, p, cr, c in zip(
            out['gtex_brain_max_tpm'],
            out['gtex_peripheral_max_tpm'],
            out['gtex_critical_max_tpm'],
            clon,
        )
    ]

    logger.info(f'Fetching HPA protein-level data for {len(symbols)} genes...')
    gencode_map = dict(zip(out['gene_symbol'], out.get('gencode_id', pd.Series(dtype=object))))
    hpa = fetch_hpa_batch(symbols, gencode_map=gencode_map)
    hpa_cols = [c for c in hpa.columns if c != 'gene_symbol']
    out = out.drop(columns=[c for c in hpa_cols if c in out.columns], errors='ignore')
    out = out.merge(hpa, on='gene_symbol', how='left')

    out['safety_score_corrected'] = [
        combined_safety_score(g, h)
        for g, h in zip(out['gtex_safety_score'], out['hpa_protein_safety_score'])
    ]
    ref_tpm = out['gtex_critical_max_tpm'].combine_first(out['gtex_brain_max_tpm'])
    out['therapeutic_index_corrected'] = [
        therapeutic_index(c, r)
        for c, r in zip(clon, ref_tpm)
    ]
    out['cns_expression_risk'] = pd.cut(
        pd.to_numeric(out['gtex_brain_max_tpm'], errors='coerce'),
        bins=[-1, 0.5, 50, 500, np.inf],
        labels=['Low', 'Moderate', 'High', 'Very High'],
    ).astype(str)
    out['peripheral_expression_risk'] = pd.cut(
        pd.to_numeric(out['gtex_critical_max_tpm'], errors='coerce'),
        bins=[-1, 0.5, 50, 500, np.inf],
        labels=['Low', 'Moderate', 'High', 'Very High'],
    ).astype(str)
    return out


def compute_corrected_scores(df: pd.DataFrame) -> pd.DataFrame:
    """4-dimension relative rank on Tier A with safety + topology gates (50% safety weight)."""
    out = df.copy()
    tier_a = out['is_bona_fide_surface'] == True  # noqa: E712

    out['hpa_ubiquitous'] = out['hpa_protein_tissue_distribution'].apply(is_ubiquitous_normal_tissue)
    out['safety_x_coverage'] = [
        safety_x_coverage(s, c)
        for s, c in zip(out['safety_score_corrected'], out['clonality'])
    ]
    out['car_t_feasibility'] = out.apply(assign_car_t_feasibility, axis=1)

    # Normalise within Tier A only (relative rank index, not absolute feasibility)
    out['expression_norm'] = 0.0
    out.loc[tier_a, 'expression_norm'] = _norm(out.loc[tier_a, 'combined_car_t_score'])
    out['literature_norm'] = _norm(out.get('literature_evidence_score', 0))
    out['ecd_accessibility_norm'] = _norm(
        out.get('conformation_score', out.get('structural_accessibility_score', 0))
    )
    out['safety_norm'] = _norm(out['safety_score_corrected'])

    out['corrected_validation_score'] = 0.0
    for col, w in CORRECTED_WEIGHTS.items():
        out['corrected_validation_score'] += w * pd.to_numeric(out[col], errors='coerce').fillna(0)

    out.loc[~tier_a, 'corrected_validation_score'] = np.nan
    disqualified = out['car_t_feasibility'].str.startswith('Filtered', na=False)
    out.loc[disqualified, 'corrected_validation_score'] = np.nan

    # Liability-laden relative rank among topology-failed but informative genes
    out['liability_laden_rank_score'] = np.nan
    liability_mask = tier_a & disqualified & out['membrane_topology_class'].isin([
        'multi_pass_transporter', 'tail_anchored_SNARE', 'multi_pass_small_loops',
    ])
    if liability_mask.any():
        sub = out.loc[liability_mask].copy()
        sub['ll_score'] = 0.0
        for col, w in CORRECTED_WEIGHTS.items():
            sub['ll_score'] += w * pd.to_numeric(sub[col], errors='coerce').fillna(0)
        out.loc[liability_mask, 'liability_laden_rank_score'] = sub['ll_score']

    out['corrected_confidence'] = out['car_t_feasibility']
    return out.sort_values('corrected_validation_score', ascending=False, na_position='last')


def build_summary(df: pd.DataFrame) -> dict:
    tier_a = df[df['is_bona_fide_surface'] == True]  # noqa: E712
    nominated = tier_a.dropna(subset=['corrected_validation_score']).nlargest(15, 'corrected_validation_score')
    excluded_top = df[df['is_bona_fide_surface'] != True].nlargest(10, 'combined_car_t_score')  # noqa: E712

    return {
        'framework': 'Rigorous CAR-T nomination framework (surfaceome + systemic safety gates)',
        'study_conclusion': assign_study_conclusion(tier_a),
        'favorable_car_t_count': int(
            tier_a.apply(
                lambda r: r['car_t_feasibility'] == 'Favorable profile', axis=1,
            ).sum()
        ) if 'car_t_feasibility' in tier_a.columns else 0,
        'ubiquitous_disqualified_count': int(tier_a['hpa_ubiquitous'].sum()) if 'hpa_ubiquitous' in tier_a.columns else 0,
        'cell_counts': {
            'raw_barcodes': RAW_CELLS,
            'post_qc_pipeline': QC_CELLS,
            'published_author_count': PUBLISHED_CELLS,
            'note': 'Barcodes were cell-called (Cell Ranger); 99.2% pass QC. 57,114 is author-reported under a different scheme.',
        },
        'surfaceome': {
            'total_input': int(len(df)),
            'tier_a_nominated': int(tier_a['is_bona_fide_surface'].sum()),
            'excluded': int((~df['is_bona_fide_surface'].fillna(False)).sum()),
            'antibody_tractable_count': int(tier_a['antibody_tractable'].sum())
            if 'antibody_tractable' in tier_a.columns else 0,
            'topology_filtered_count': int(
                tier_a['car_t_feasibility'].str.contains('topology|tail-anchored', case=False, na=False).sum()
            ) if 'car_t_feasibility' in tier_a.columns else 0,
        },
        'gtex': {
            'mapping_ok': int(df['gtex_mapping_ok'].sum()) if 'gtex_mapping_ok' in df.columns else 0,
            'ptgds_brain_max_tpm': float(
                df.loc[df['gene_symbol'] == 'PTGDS', 'gtex_brain_max_tpm'].iloc[0]
            ) if 'PTGDS' in df['gene_symbol'].values else None,
        },
        'hpa': {
            'mapping_ok': int(df['hpa_mapping_ok'].sum()) if 'hpa_mapping_ok' in df.columns else 0,
            'data_ok': int(df['hpa_data_ok'].sum()) if 'hpa_data_ok' in df.columns else 0,
        },
        'weights': CORRECTED_WEIGHTS,
        'top_nominated_surface_antigens': nominated[[
            c for c in [
                'gene_symbol', 'corrected_validation_score', 'corrected_confidence',
                'gtex_brain_max_tpm', 'gtex_safety_score', 'hpa_protein_safety_score',
                'hpa_blood_ms_pg_l', 'hpa_protein_tissue_distribution',
                'safety_score_corrected', 'safety_x_coverage', 'car_t_feasibility',
                'clonality', 'conformation_score',
            ] if c in nominated.columns
        ]].to_dict('records'),
        'excluded_former_top_genes': excluded_top[[
            'gene_symbol', 'combined_car_t_score', 'surfaceome_tier', 'surfaceome_summary',
        ]].to_dict('records'),
    }


def update_structural_ranking_conformation_only(logger) -> None:
    """Re-rank by ECD/conformation only; HADDOCK scores reported separately, not in ranking."""
    conf_path = VALIDATION_DIR / 'target_conformation_assessment.csv'
    if not conf_path.exists():
        return
    conf = pd.read_csv(conf_path)
    conf = conf[conf['extracellular_length'].fillna(0) > 0].copy()
    conf['ecd_accessibility_rank_score'] = _norm(conf['conformation_score'])
    conf = conf.sort_values('ecd_accessibility_rank_score', ascending=False)
    out_path = VALIDATION_DIR / 'ecd_accessibility_ranking.csv'
    conf.to_csv(out_path, index=False)
    logger.info(f'ECD accessibility ranking (no HADDOCK): {out_path}')


def patch_config_cell_count() -> None:
    cfg_path = project_root / 'config' / 'config.yaml'
    text = cfg_path.read_text(encoding='utf-8')
    text = text.replace('total_cells: 57114', f'total_cells: {QC_CELLS}  # post-QC pipeline cells')
    if 'raw_cells:' not in text:
        text = text.replace(
            f'total_cells: {QC_CELLS}',
            f'raw_cells: {RAW_CELLS}\n  total_cells: {QC_CELLS}  # post-QC pipeline cells\n  published_author_cells: {PUBLISHED_CELLS}',
        )
    cfg_path.write_text(text, encoding='utf-8')


def main():
    logger = setup_logger()
    logger.info('=' * 80)
    logger.info('SCIENTIFIC VALIDITY CORRECTIONS')
    logger.info('=' * 80)

    df = _load_targets()
    logger.info(f'Loaded {len(df)} ranked targets')
    df = _merge_conformation(df)
    df = _merge_literature(df)
    df = run_surfaceome_and_gtex(df, logger)
    df = compute_corrected_scores(df)

    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = VALIDATION_DIR / 'corrected_surfaceome_validation.csv'
    df.to_csv(out_csv, index=False)
    logger.info(f'Saved: {out_csv}')

    summary = build_summary(df)
    summary_path = VALIDATION_DIR / 'corrected_validation_summary.json'
    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding='utf-8')
    logger.info(f'Saved: {summary_path}')

    # Tier A shortlist table
    tier_a = df[df['is_bona_fide_surface'] == True].copy()  # noqa: E712
    ecd_col = 'extracellular_length_y' if 'extracellular_length_y' in tier_a.columns else 'extracellular_length'
    cols = [
        'gene_symbol', 'corrected_validation_score', 'liability_laden_rank_score', 'corrected_confidence',
        'combined_car_t_score', 'clonality', 'gtex_brain_max_tpm', 'gtex_critical_max_tpm',
        'gtex_whole_blood_tpm', 'gtex_safety_score', 'hpa_protein_safety_score',
        'hpa_blood_ms_pg_l', 'hpa_protein_tissue_distribution',
        'safety_score_corrected', 'safety_x_coverage', 'car_t_feasibility',
        'membrane_topology_class', 'antibody_tractable', 'max_ecd_loop_aa', 'topology_rationale',
        'hpa_ubiquitous', 'therapeutic_index_corrected',
        'cns_expression_risk', 'peripheral_expression_risk',
        'conformation_score', ecd_col, 'surfaceome_tier',
    ]
    cols = [c for c in cols if c in tier_a.columns]
    shortlist = tier_a.sort_values(
        ['corrected_validation_score', 'safety_x_coverage'],
        ascending=[False, False],
        na_position='last',
    )[cols]
    shortlist_path = VALIDATION_DIR / 'bona_fide_surface_shortlist.csv'
    shortlist.to_csv(shortlist_path, index=False)
    logger.info(f'Tier A shortlist ({len(shortlist)}): {shortlist_path}')

    update_structural_ranking_conformation_only(logger)
    patch_config_cell_count()

    logger.info('\n--- Tier A nominated surface antigens (top 10) ---')
    for i, row in shortlist.head(10).iterrows():
        logger.info(
            f"  {row['gene_symbol']}: score={row['corrected_validation_score']:.3f} "
            f"brain_TPM={row['gtex_brain_max_tpm']:.1f} clonality={row['clonality']:.1f}%"
        )

    logger.info('\n--- Excluded former top genes ---')
    for sym in ['LDHA', 'MGMT', 'FOXC1', 'AKAP9', 'PTGDS', 'CPE', 'LGALS3']:
        row = df[df['gene_symbol'] == sym]
        if not row.empty:
            r = row.iloc[0]
            logger.info(f"  {sym}: {r.get('surfaceome_summary')} (CAR-T score was {r.get('combined_car_t_score', 0):.1f})")


if __name__ == '__main__':
    main()
