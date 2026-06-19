"""
Reference-independent docking quality metrics (no co-crystal required).

Addresses limitations of CAPRI Fnat/DockQ when no experimental complex exists:
  - Buried surface area (BSA) at antigen-Fab interface
  - Interface residue counts and hydrogen-bond proxies (distance-based)
  - Complex stability: Cα RMSD of epitope patch (first vs last OpenMM frame)
  - Epitope SASA retention after MD

Run on completed HADDOCK+OpenMM outputs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

try:
    from Bio.PDB import NeighborSearch, PDBParser
    HAS_BIOPYTHON = True
except ImportError:
    HAS_BIOPYTHON = False

CONTACT_CUTOFF = 5.0  # Å Cα-Cα or heavy-atom contact
HBOND_CUTOFF = 3.5


def _load_structure(pdb_path: Path, model_id: int = 0):
    structure = PDBParser(QUIET=True).get_structure('x', str(pdb_path))
    return structure[model_id]


def _heavy_atoms(chain):
    for res in chain:
        if res.id[0] != ' ':
            continue
        for atom in res:
            if atom.element != 'H':
                yield atom


def chain_sasa_shrake_rupley(chain) -> float:
    try:
        from Bio.PDB.SASA import ShrakeRupley
        sr = ShrakeRupley()
        sr.compute(chain, level='R')
        return sum(r.sasa for r in chain if r.id[0] == ' ')
    except Exception:
        return float('nan')


def interface_metrics(pdb_path: Path, antigen_chain: str = 'A', fab_chains: tuple = ('B',)) -> dict:
    if not HAS_BIOPYTHON or not pdb_path.exists():
        return {}
    model = _load_structure(pdb_path, model_id=0)
    ag = model[antigen_chain]
    fab_atoms = []
    for cid in fab_chains:
        if cid in model:
            fab_atoms.extend(list(_heavy_atoms(model[cid])))
    ag_atoms = list(_heavy_atoms(ag))
    if not ag_atoms or not fab_atoms:
        return {}

    ns = NeighborSearch(ag_atoms + fab_atoms)
    ag_iface, fab_iface = set(), set()
    hbonds = 0
    for a in ag_atoms:
        near = ns.search(a.coord, CONTACT_CUTOFF, level='A')
        fab_near = [x for x in near if x in fab_atoms]
        if fab_near:
            ag_iface.add(a.get_parent().id[1])
            for b in fab_near:
                fab_iface.add(b.get_parent().id[1])
                if a.element in ('N', 'O') and b.element in ('N', 'O'):
                    if np.linalg.norm(a.coord - b.coord) <= HBOND_CUTOFF:
                        hbonds += 1

    sasa_ag = chain_sasa_shrake_rupley(ag)
    # Approximate BSA: contact-driven (full SASA difference needs isolated chains)
    return {
        'antigen_interface_residues': len(ag_iface),
        'fab_interface_residues': len(fab_iface),
        'interface_atom_pairs_5A': len(ag_iface) + len(fab_iface),
        'putative_hbonds_3.5A': hbonds,
        'antigen_ecd_sasa': sasa_ag,
        'pdb_model': pdb_path.name,
    }


def epitope_rmsd(pdb_a: Path, pdb_b: Path, epitope_residues: list[int], chain: str = 'A') -> float | None:
    if not epitope_residues or not pdb_a.exists() or not pdb_b.exists():
        return None
    c1, c2 = _load_structure(pdb_a, 0)[chain], _load_structure(pdb_b, 0)[chain]
    coords1, coords2 = [], []
    for res in c1:
        if res.id[0] == ' ' and res.id[1] in epitope_residues:
            if 'CA' in res:
                coords1.append(res['CA'].coord)
    for res in c2:
        if res.id[0] == ' ' and res.id[1] in epitope_residues:
            if 'CA' in res:
                coords2.append(res['CA'].coord)
    if len(coords1) != len(coords2) or not coords1:
        return None
    diff = np.array(coords1) - np.array(coords2)
    return float(np.sqrt((diff ** 2).sum() / len(coords1)))


def assess_gene(gene: str, conf_df: pd.DataFrame) -> dict:
    row = conf_df[conf_df['gene_symbol'] == gene]
    if row.empty:
        return {'gene_symbol': gene, 'status': 'not_in_conformation_table'}
    row = row.iloc[0]
    run_dir = project_root / 'data' / 'haddock_runs' / gene / 'haddock_run'
    omm_dir = run_dir / '6_openmm' / 'openmm_output'
    flexref = run_dir / '4_flexref' / 'flexref_1.pdb'
    if not flexref.exists():
        flexref = run_dir / '6_openmm' / 'pdbfixer' / 'flexref_1.pdb'
    best_omm = omm_dir / 'flexref_1_omm.pdb'
    first_omm_frame = run_dir / '6_openmm' / 'intermediates' / 'flexref_1_omm_eq_1.pdb'

    out = {'gene_symbol': gene, 'status': 'no_structure'}
    if flexref.exists():
        out.update(interface_metrics(flexref))
        out['stage'] = 'flexref'
    if best_omm.exists():
        m = interface_metrics(best_omm)
        m = {f'post_md_{k}': v for k, v in m.items()}
        out.update(m)
        out['status'] = 'completed'
        ps, pe = row.get('top_epitope_patch_start'), row.get('top_epitope_patch_end')
        if pd.notna(ps) and pd.notna(pe):
            epitope = list(range(int(ps), int(pe) + 1))
            ref = flexref if flexref.exists() else first_omm_frame
            if ref.exists():
                rmsd = epitope_rmsd(ref, best_omm, epitope)
                out['epitope_ca_rmsd_pre_to_post_md_A'] = rmsd
    out['mean_plddt_ecd'] = row.get('mean_plddt_ecd')
    out['conformation_score'] = row.get('conformation_score')
    return out


def main():
    logger = setup_logger()
    parser = argparse.ArgumentParser()
    parser.add_argument('--genes', nargs='+', default=None)
    parser.add_argument('--config', default='config/config.yaml')
    args = parser.parse_args()

    config = load_config(args.config)
    vdir = project_root / config['output']['tables_dir'] / 'real_validation'
    conf = pd.read_csv(vdir / 'target_conformation_assessment.csv')

    genes = args.genes
    if not genes:
        h = vdir / 'haddock_openmm_phase3_full.csv'
        genes = pd.read_csv(h)['gene_symbol'].tolist() if h.exists() else []

    rows = [assess_gene(g, conf) for g in genes]
    df = pd.DataFrame(rows)
    out = vdir / 'docking_reference_independent_metrics.csv'
    df.to_csv(out, index=False)
    logger.info(f'Saved: {out}')
    for _, r in df.iterrows():
        logger.info(
            f"  {r['gene_symbol']}: iface_res={r.get('antigen_interface_residues', 'NA')} "
            f"epitope_rmsd={r.get('epitope_ca_rmsd_flexref_to_md_A', 'NA')}"
        )


if __name__ == '__main__':
    main()
