"""
Module 17: Target Conformation Assessment (Phase 1 + 2 + 3)

Phase 1: AlphaFold structure acquisition, ECD residue mapping, pLDDT
Phase 2: SASA, epitope propensity, conformation accessibility scoring
Phase 3: Epitope patch identification and Fab-template docking proxy
"""
import sys
from pathlib import Path
import warnings
import json
import time
import re

warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger
from scripts.utils.uniprot_topology import get_uniprot_features, fetch_uniprot_entry

try:
    import freesasa
    HAS_FREESASA = True
except ImportError:
    HAS_FREESASA = False

try:
    from Bio.PDB import PDBParser, PDBIO
    from Bio.PDB.SASA import ShrakeRupley
    HAS_BIOPYTHON = True
except ImportError:
    HAS_BIOPYTHON = False

# Amino acid propensity for antibody epitopes (normalized scale)
EPITOPE_PROPENSITY = {
    'K': 1.0, 'R': 0.95, 'E': 0.85, 'Q': 0.8, 'D': 0.75,
    'N': 0.7, 'Y': 0.65, 'W': 0.6, 'H': 0.55, 'S': 0.5,
    'T': 0.45, 'A': 0.4, 'G': 0.35, 'P': 0.3, 'F': 0.55,
    'L': 0.35, 'I': 0.3, 'M': 0.35, 'V': 0.3, 'C': 0.4,
}

FAB_TEMPLATE_PDB = '7JIC'  # anti-CD19 Fab (public structure for docking proxy)
PHASE3_DEFAULT_GENES = ['FOXC1', 'SLC7A2', 'DCN', 'ITGBL1', 'CD9']
DPI = 300


def _parse_ecd_ranges(ecd_ranges_str: str) -> list:
    ranges = []
    if not ecd_ranges_str:
        return ranges
    for part in str(ecd_ranges_str).split(';'):
        if '-' in part:
            s, e = part.split('-', 1)
            ranges.append((int(s), int(e)))
    return ranges


def _residue_in_ranges(resnum: int, ranges: list) -> bool:
    return any(s <= resnum <= e for s, e in ranges)


def _is_valid_pdb_file(pdb_path: Path) -> bool:
    if not pdb_path.exists() or pdb_path.stat().st_size < 500:
        return False
    with open(pdb_path, 'rb') as handle:
        header = handle.read(200)
    return b'ATOM' in header or b'HEADER' in header


def download_alphafold_pdb(uniprot_id: str, output_dir: Path) -> Path | None:
    output_dir.mkdir(parents=True, exist_ok=True)
    pdb_path = output_dir / f"AF-{uniprot_id}-F1-model_v6.pdb"
    if _is_valid_pdb_file(pdb_path):
        return pdb_path

    versions = ['v6', 'v4', 'v3']
    for version in versions:
        url = f"https://alphafold.ebi.ac.uk/files/AF-{uniprot_id}-F1-model_{version}.pdb"
        try:
            response = requests.get(url, timeout=60)
            if response.status_code == 200 and len(response.content) > 500:
                if b'ATOM' not in response.content[:500] and b'HEADER' not in response.content[:500]:
                    continue
                pdb_path.write_bytes(response.content)
                if _is_valid_pdb_file(pdb_path):
                    return pdb_path
        except Exception:
            continue

    try:
        api_url = f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}"
        response = requests.get(api_url, timeout=30)
        if response.status_code == 200:
            payload = response.json()
            entry = payload[0] if isinstance(payload, list) else payload
            pdb_url = entry.get('pdbUrl') or entry.get('cifUrl')
            if pdb_url:
                pdb_response = requests.get(pdb_url, timeout=60)
                if pdb_response.status_code == 200:
                    pdb_path.write_bytes(pdb_response.content)
                    return pdb_path
    except Exception:
        pass

    return None


def _per_residue_plddt(pdb_path: Path) -> dict:
    """AlphaFold stores pLDDT in the B-factor column."""
    plddt = {}
    with open(pdb_path, 'r', encoding='utf-8', errors='ignore') as handle:
        for line in handle:
            if not line.startswith('ATOM'):
                continue
            resnum = int(line[22:26])
            atom_name = line[12:16].strip()
            if atom_name != 'CA':
                continue
            plddt[resnum] = float(line[60:66])
    return plddt


def _per_residue_sasa_freesasa(pdb_path: Path) -> dict:
    structure = freesasa.Structure(str(pdb_path))
    result = freesasa.calc(structure)
    sasa = {}
    for chain_areas in result.residueAreas().values():
        for res_id, area in chain_areas.items():
            sasa[int(res_id)] = float(area.total)
    return sasa


def _per_residue_sasa_biopython(pdb_path: Path) -> dict:
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('af', str(pdb_path))
    sr = ShrakeRupley()
    sr.compute(structure, level='R')
    sasa = {}
    for model in structure:
        for chain in model:
            for residue in chain:
                if residue.id[0] != ' ':
                    continue
                sasa[int(residue.id[1])] = float(residue.sasa)
    return sasa


def _per_residue_sasa(pdb_path: Path) -> dict:
    if HAS_FREESASA:
        try:
            return _per_residue_sasa_freesasa(pdb_path)
        except Exception:
            pass
    if HAS_BIOPYTHON:
        try:
            return _per_residue_sasa_biopython(pdb_path)
        except Exception:
            pass
    return {}


def _sequence_from_uniprot(uniprot_id: str) -> str:
    entry = fetch_uniprot_entry(uniprot_id)
    if not entry:
        return ''
    return entry.get('sequence', {}).get('value', '')


def _epitope_propensity_score(sequence: str, resnum: int) -> float:
    if resnum < 1 or resnum > len(sequence):
        return 0.0
    aa = sequence[resnum - 1]
    return EPITOPE_PROPENSITY.get(aa, 0.3)


def _identify_epitope_patches(
    ecd_residues: list,
    sasa_map: dict,
    plddt_map: dict,
    sequence: str,
    min_patch_size: int = 5,
    sasa_threshold: float = 25.0,
) -> list:
    scored = []
    for res in ecd_residues:
        sasa = sasa_map.get(res, 0.0)
        plddt = plddt_map.get(res, 0.0)
        prop = _epitope_propensity_score(sequence, res)
        if sasa >= sasa_threshold and plddt >= 50:
            scored.append((res, sasa, plddt, prop))

    if not scored:
        return []

    patches = []
    current = [scored[0]]
    for item in scored[1:]:
        if item[0] - current[-1][0] <= 3:
            current.append(item)
        else:
            if len(current) >= min_patch_size:
                patches.append(current)
            current = [item]
    if len(current) >= min_patch_size:
        patches.append(current)

    patch_summaries = []
    for patch in patches:
        residues = [p[0] for p in patch]
        mean_sasa = np.mean([p[1] for p in patch])
        mean_plddt = np.mean([p[2] for p in patch])
        mean_prop = np.mean([p[3] for p in patch])
        patch_summaries.append({
            'start': min(residues),
            'end': max(residues),
            'size': len(residues),
            'mean_sasa': mean_sasa,
            'mean_plddt': mean_plddt,
            'mean_propensity': mean_prop,
            'residues': residues,
        })

    patch_summaries.sort(
        key=lambda x: x['mean_sasa'] * x['mean_plddt'] * x['size'],
        reverse=True,
    )
    return patch_summaries


def _get_ca_coords(pdb_path: Path, resnums: list) -> np.ndarray:
    coords = []
    wanted = set(resnums)
    with open(pdb_path, 'r', encoding='utf-8', errors='ignore') as handle:
        for line in handle:
            if not line.startswith('ATOM'):
                continue
            atom = line[12:16].strip()
            if atom != 'CA':
                continue
            resnum = int(line[22:26])
            if resnum in wanted:
                coords.append([
                    float(line[30:38]),
                    float(line[38:46]),
                    float(line[46:54]),
                ])
    return np.array(coords, dtype=float) if coords else np.empty((0, 3))


def download_fab_template(output_dir: Path) -> Path | None:
    output_dir.mkdir(parents=True, exist_ok=True)
    pdb_path = output_dir / f"{FAB_TEMPLATE_PDB}.pdb"
    if pdb_path.exists():
        return pdb_path
    url = f"https://files.rcsb.org/download/{FAB_TEMPLATE_PDB}.pdb"
    try:
        response = requests.get(url, timeout=60)
        if response.status_code == 200:
            pdb_path.write_bytes(response.content)
            return pdb_path
    except Exception:
        pass
    return None


def _fab_paratope_coords(fab_pdb: Path) -> np.ndarray:
    """Extract coordinates from antibody variable domain residues (chain A/B, res 1-120)."""
    coords = []
    with open(fab_pdb, 'r', encoding='utf-8', errors='ignore') as handle:
        for line in handle:
            if not line.startswith('ATOM'):
                continue
            chain = line[21]
            if chain not in ('A', 'B', 'H', 'L'):
                continue
            resnum = int(line[22:26])
            if resnum > 130:
                continue
            atom = line[12:16].strip()
            if atom != 'CA':
                continue
            coords.append([
                float(line[30:38]),
                float(line[38:46]),
                float(line[46:54]),
            ])
    return np.array(coords, dtype=float) if coords else np.empty((0, 3))


def _docking_proxy_score(epitope_coords: np.ndarray, fab_coords: np.ndarray) -> float:
    """Rigid-body docking proxy: translate Fab paratope centroid to epitope patch centroid."""
    if epitope_coords.size == 0 or fab_coords.size == 0:
        return 0.0

    epitope_centroid = epitope_coords.mean(axis=0)
    fab_centroid = fab_coords.mean(axis=0)
    translated_fab = fab_coords - fab_centroid + epitope_centroid

    # Pairwise min distance between paratope and epitope C-alpha atoms
    diff = translated_fab[:, None, :] - epitope_coords[None, :, :]
    pairwise = np.linalg.norm(diff, axis=2)
    min_dist = float(pairwise.min())
    mean_min_dist = float(pairwise.min(axis=1).mean())

    contact_score = max(0.0, 1.0 - min_dist / 8.0)
    proximity_score = max(0.0, 1.0 - mean_min_dist / 15.0)
    return float(np.clip(0.65 * contact_score + 0.35 * proximity_score, 0.0, 1.0))


def assess_target_conformation(
    gene_symbol: str,
    structure_dir: Path,
    topology: dict | None = None,
) -> dict:
    topology = topology or get_uniprot_features(gene_symbol)
    if not topology:
        return {
            'gene_symbol': gene_symbol,
            'uniprot_id': None,
            'extracellular_length': 0,
            'alphafold_available': False,
            'conformation_score': 0.0,
            'structural_accessibility_score': 0.0,
            'surface_domain_accessible': False,
            'error': 'no_uniprot',
        }

    uniprot_id = topology.get('uniprot_id')
    ecd_ranges = topology.get('ecd_residue_ranges') or _parse_ecd_ranges(
        topology.get('ecd_residue_ranges_str', '')
    )
    extracellular_length = int(topology.get('extracellular_length', 0) or 0)
    sequence = _sequence_from_uniprot(uniprot_id) if uniprot_id else ''

    pdb_path = download_alphafold_pdb(uniprot_id, structure_dir) if uniprot_id else None
    alphafold_available = pdb_path is not None

    ecd_residues = []
    if ecd_ranges and sequence:
        for start, end in ecd_ranges:
            ecd_residues.extend(range(start, end + 1))
    elif extracellular_length > 0 and sequence:
        ecd_residues = list(range(1, min(extracellular_length, len(sequence)) + 1))

    plddt_map = _per_residue_plddt(pdb_path) if pdb_path else {}
    sasa_map = _per_residue_sasa(pdb_path) if pdb_path else {}

    ecd_plddt_vals = [plddt_map[r] for r in ecd_residues if r in plddt_map]
    ecd_sasa_vals = [sasa_map[r] for r in ecd_residues if r in sasa_map]

    mean_plddt_ecd = float(np.mean(ecd_plddt_vals)) if ecd_plddt_vals else 0.0
    mean_sasa_ecd = float(np.mean(ecd_sasa_vals)) if ecd_sasa_vals else 0.0
    exposed_fraction = (
        sum(1 for v in ecd_sasa_vals if v >= 25.0) / len(ecd_sasa_vals)
        if ecd_sasa_vals else 0.0
    )

    propensity_vals = [_epitope_propensity_score(sequence, r) for r in ecd_residues]
    mean_epitope_propensity = float(np.mean(propensity_vals)) if propensity_vals else 0.0

    glyco = int(topology.get('glycosylation_sites', 0) or 0)
    glyco_penalty = min(0.3, glyco * 0.03)

    ecd_length_score = min(1.0, extracellular_length / 100.0) if extracellular_length else 0.0
    plddt_score = min(1.0, mean_plddt_ecd / 90.0) if mean_plddt_ecd else 0.0
    sasa_score = min(1.0, mean_sasa_ecd / 80.0) if mean_sasa_ecd else 0.0
    exposure_score = exposed_fraction
    propensity_score = mean_epitope_propensity

    conformation_score = (
        0.25 * sasa_score
        + 0.25 * exposure_score
        + 0.20 * plddt_score
        + 0.15 * ecd_length_score
        + 0.15 * propensity_score
        - glyco_penalty
    )
    conformation_score = float(np.clip(conformation_score, 0.0, 1.0))

    # Layer 1 compatible structural accessibility score
    structural_score = 0.0
    if topology.get('is_membrane') or topology.get('is_secreted'):
        structural_score += 0.2
    if extracellular_length > 50:
        structural_score += 0.3
    elif extracellular_length > 20:
        structural_score += 0.15
    if alphafold_available:
        structural_score += 0.15
    structural_score += 0.35 * conformation_score
    structural_score = float(min(structural_score, 1.0))

    patches = _identify_epitope_patches(
        ecd_residues, sasa_map, plddt_map, sequence,
    )
    top_patch = patches[0] if patches else None

    return {
        'gene_symbol': gene_symbol,
        'uniprot_id': uniprot_id,
        'protein_name': topology.get('protein_name', ''),
        'extracellular_length': extracellular_length,
        'intracellular_length': int(topology.get('intracellular_length', 0) or 0),
        'ecd_residue_ranges_str': topology.get('ecd_residue_ranges_str', ''),
        'is_secreted': bool(topology.get('is_secreted')),
        'is_membrane': bool(topology.get('is_membrane')),
        'alphafold_available': alphafold_available,
        'mean_plddt_ecd': mean_plddt_ecd,
        'mean_sasa_ecd': mean_sasa_ecd,
        'ecd_exposed_fraction': exposed_fraction,
        'mean_epitope_propensity': mean_epitope_propensity,
        'glycosylation_sites': glyco,
        'conformation_score': conformation_score,
        'structural_accessibility_score': structural_score,
        'surface_domain_accessible': structural_score >= 0.7,
        'top_epitope_patch_start': top_patch['start'] if top_patch else None,
        'top_epitope_patch_end': top_patch['end'] if top_patch else None,
        'top_epitope_patch_size': top_patch['size'] if top_patch else 0,
        'top_epitope_patch_mean_sasa': top_patch['mean_sasa'] if top_patch else 0.0,
        'top_epitope_patch_mean_plddt': top_patch['mean_plddt'] if top_patch else 0.0,
        'pdb_path': str(pdb_path) if pdb_path else '',
        'patches_json': json.dumps(patches[:3]),
    }


def run_phase3_docking(
    assessment_df: pd.DataFrame,
    structure_dir: Path,
    fab_dir: Path,
    gene_symbols: list | None = None,
) -> pd.DataFrame:
    genes = gene_symbols or PHASE3_DEFAULT_GENES
    fab_pdb = download_fab_template(fab_dir)
    fab_coords = _fab_paratope_coords(fab_pdb) if fab_pdb else np.empty((0, 3))

    rows = []
    for gene in genes:
        row = assessment_df[assessment_df['gene_symbol'] == gene]
        if row.empty:
            continue
        row = row.iloc[0]
        pdb_path = Path(str(row.get('pdb_path', '')))
        if not pdb_path.exists():
            uniprot_id = row.get('uniprot_id')
            if uniprot_id:
                pdb_path = download_alphafold_pdb(uniprot_id, structure_dir)

        patch_start = row.get('top_epitope_patch_start')
        patch_end = row.get('top_epitope_patch_end')
        epitope_residues = []
        if pd.notna(patch_start) and pd.notna(patch_end):
            epitope_residues = list(range(int(patch_start), int(patch_end) + 1))

        epitope_coords = _get_ca_coords(pdb_path, epitope_residues) if pdb_path else np.empty((0, 3))
        docking_score = _docking_proxy_score(epitope_coords, fab_coords)

        peptide = ''
        uniprot_id = row.get('uniprot_id')
        if uniprot_id and epitope_residues:
            seq = _sequence_from_uniprot(uniprot_id)
            if seq:
                mid = epitope_residues[len(epitope_residues) // 2]
                start = max(0, mid - 5)
                peptide = seq[start:start + 11]

        rows.append({
            'gene_symbol': gene,
            'uniprot_id': uniprot_id,
            'fab_template_pdb': FAB_TEMPLATE_PDB,
            'epitope_patch_start': patch_start,
            'epitope_patch_end': patch_end,
            'epitope_peptide_11mer': peptide,
            'docking_proxy_score': docking_score,
            'docking_readiness': 'High' if docking_score >= 0.6 else (
                'Moderate' if docking_score >= 0.4 else 'Low'
            ),
            'conformation_score': row.get('conformation_score'),
            'mean_plddt_ecd': row.get('mean_plddt_ecd'),
            'mean_sasa_ecd': row.get('mean_sasa_ecd'),
        })

    return pd.DataFrame(rows)


def create_conformation_figure(
    assessment_df: pd.DataFrame,
    docking_df: pd.DataFrame,
    output_path: Path,
    top_n: int = 10,
):
    top = assessment_df.nlargest(top_n, 'conformation_score').copy()
    genes = top['gene_symbol'].tolist()

    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)

    ax_a = fig.add_subplot(gs[0, 0])
    x = np.arange(len(genes))
    width = 0.35
    ax_a.bar(x - width / 2, top['mean_plddt_ecd'], width, label='Mean pLDDT (ECD)', color='#4C78A8')
    ax_a.bar(x + width / 2, top['mean_sasa_ecd'], width, label='Mean SASA (ECD, Å²)', color='#F58518')
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(genes, rotation=35, ha='right')
    ax_a.set_title('(A) ECD structure confidence and solvent exposure', fontweight='bold')
    ax_a.legend(fontsize=8)
    ax_a.grid(axis='y', alpha=0.3)

    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.barh(genes[::-1], top['conformation_score'].values[::-1], color='#54A24B')
    ax_b.set_xlabel('Conformation score')
    ax_b.set_title('(B) Target conformation accessibility score', fontweight='bold')
    ax_b.set_xlim(0, 1)
    ax_b.grid(axis='x', alpha=0.3)

    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.scatter(
        top['extracellular_length'],
        top['conformation_score'],
        s=80,
        c=top['mean_plddt_ecd'],
        cmap='viridis',
        edgecolors='black',
        linewidths=0.5,
    )
    for _, r in top.iterrows():
        ax_c.annotate(
            r['gene_symbol'],
            (r['extracellular_length'], r['conformation_score']),
            fontsize=8,
            xytext=(4, 4),
            textcoords='offset points',
        )
    ax_c.set_xlabel('Extracellular domain length (aa)')
    ax_c.set_ylabel('Conformation score')
    ax_c.set_title('(C) ECD length vs conformation score', fontweight='bold')
    ax_c.grid(alpha=0.3)

    ax_d = fig.add_subplot(gs[1, 1])
    haddock_path = project_root / 'results' / 'tables' / 'real_validation' / 'haddock_openmm_phase3_full.csv'
    if haddock_path.exists():
        hdf = pd.read_csv(haddock_path)
        hsub = hdf[hdf['gene_symbol'].isin(genes) & hdf['haddock_score'].notna()]
        if not hsub.empty:
            ax_d.barh(
                hsub['gene_symbol'], hsub['haddock_score'].astype(float),
                color='#4C78A8', edgecolor='black', linewidth=0.5,
            )
            ax_d.set_xlabel('HADDOCK score (flexref)')
            ax_d.set_title('(D) HADDOCK3+OpenMM (prioritized)', fontweight='bold')
            ax_d.grid(axis='x', alpha=0.3)
        elif not docking_df.empty:
            dock = docking_df.set_index('gene_symbol').reindex(genes).dropna(subset=['docking_proxy_score'])
            if not dock.empty:
                ax_d.bar(dock.index, dock['docking_proxy_score'], color='#54A24B')
                ax_d.set_ylim(0, 1)
                ax_d.set_title('(D) Docking proxy', fontweight='bold')
    elif not docking_df.empty:
        dock = docking_df.set_index('gene_symbol').reindex(genes).dropna(subset=['docking_proxy_score'])
        if not dock.empty:
            ax_d.bar(dock.index, dock['docking_proxy_score'], color='#54A24B')
            ax_d.set_ylim(0, 1)
            ax_d.set_title('(D) Docking proxy', fontweight='bold')
    else:
        ax_d.text(0.5, 0.5, 'No docking data', ha='center', va='center')
        ax_d.set_axis_off()

    fig.suptitle(
        'Target conformation assessment for CAR-T accessibility',
        fontsize=14,
        fontweight='bold',
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def run_conformation_assessment(
    config_path: str = 'config/config.yaml',
    targets_file: str | None = None,
    phase3_genes: list | None = None,
    skip_phase3: bool = False,
):
    config = load_config(config_path)
    logger = setup_logger()

    tables_dir = project_root / config['output']['tables_dir']
    figures_dir = project_root / config['output']['figures_dir']
    validation_dir = tables_dir / 'real_validation'
    validation_dir.mkdir(parents=True, exist_ok=True)

    if targets_file:
        targets_path = Path(targets_file)
    else:
        pathway_path = tables_dir / 'ranked_car_t_targets_pathway_annotated.csv'
        ranked_path = tables_dir / 'ranked_car_t_targets.csv'
        targets_path = pathway_path if pathway_path.exists() else ranked_path

    if not targets_path.exists():
        raise FileNotFoundError(f"Targets file not found: {targets_path}")

    targets_df = pd.read_csv(targets_path)
    gene_symbols = (
        targets_df['gene_symbol']
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )
    gene_symbols = [
        g for g in gene_symbols
        if g and not g.startswith('ENSG') and g.lower() != 'nan'
    ]
    logger.info(f"Module 17: assessing conformation for {len(gene_symbols)} targets")

    structure_dir = project_root / 'data' / 'external' / 'alphafold_structures'
    fab_dir = project_root / 'data' / 'external' / 'fab_templates'

    results = []
    for i, gene in enumerate(gene_symbols, 1):
        logger.info(f"  [{i}/{len(gene_symbols)}] {gene}")
        topology = get_uniprot_features(gene)
        result = assess_target_conformation(gene, structure_dir, topology=topology)
        results.append(result)
        time.sleep(0.05)

    assessment_df = pd.DataFrame(results)
    assessment_path = validation_dir / 'target_conformation_assessment.csv'
    assessment_df.to_csv(assessment_path, index=False)
    logger.info(f"Saved: {assessment_path}")

    structural_path = validation_dir / 'structural_validation_real_data.csv'
    structural_cols = [
        'gene_symbol', 'uniprot_id', 'protein_name', 'extracellular_length',
        'intracellular_length', 'alphafold_available', 'mean_plddt_ecd',
        'mean_sasa_ecd', 'ecd_exposed_fraction', 'conformation_score',
        'structural_accessibility_score', 'surface_domain_accessible',
        'top_epitope_patch_start', 'top_epitope_patch_end',
    ]
    assessment_df[structural_cols].to_csv(structural_path, index=False)
    logger.info(f"Updated Layer 1 structural validation: {structural_path}")

    docking_df = pd.DataFrame()
    if not skip_phase3:
        phase3_genes = phase3_genes or PHASE3_DEFAULT_GENES
        logger.info(f"Phase 3 docking proxy for: {phase3_genes}")
        docking_df = run_phase3_docking(
            assessment_df, structure_dir, fab_dir, gene_symbols=phase3_genes,
        )
        docking_path = validation_dir / 'target_docking_assessment.csv'
        docking_df.to_csv(docking_path, index=False)
        logger.info(f"Saved Phase 3 docking: {docking_path}")

    figure_path = figures_dir / 'figure_target_conformation_assessment.png'
    create_conformation_figure(assessment_df, docking_df, figure_path)
    logger.info(f"Saved figure: {figure_path}")

    return {
        'assessment_df': assessment_df,
        'docking_df': docking_df,
        'assessment_path': assessment_path,
        'structural_path': structural_path,
        'figure_path': figure_path,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Module 17: Target conformation assessment')
    parser.add_argument('--config', default='config/config.yaml')
    parser.add_argument('--targets-file', default=None)
    parser.add_argument('--skip-phase3', action='store_true')
    parser.add_argument('--phase3-genes', nargs='+', default=PHASE3_DEFAULT_GENES)
    args = parser.parse_args()

    run_conformation_assessment(
        config_path=args.config,
        targets_file=args.targets_file,
        phase3_genes=args.phase3_genes,
        skip_phase3=args.skip_phase3,
    )


if __name__ == '__main__':
    main()
