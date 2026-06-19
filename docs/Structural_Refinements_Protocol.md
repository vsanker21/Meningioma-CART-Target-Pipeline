# Structural Refinements Protocol

Automated HADDOCK3+OpenMM refinement pipeline (`scripts/21_haddock_refinements.py`).

## Phases

| Phase | Script flag | Run directory | Description |
|-------|-------------|---------------|-------------|
| Extended Phase 3 | `--extended` | `data/haddock_runs/{GENE}/` | Production docking on 12 conformation-ranked surface targets (7 new if not already complete) |
| Full Fab H+L | `--full-fab` | `data/haddock_runs/{GENE}_fullFab/` | **3-molecule** HADDOCK: antigen + `fab_heavy.pdb` (segid B) + `fab_light.pdb` (segid C) from 7JIC |
| Longer MD | `--long-md` | `data/haddock_runs/{GENE}_longMD/output/` | **+4 ns OpenMM continuation** from top post-1 ns pose (~5 ns cumulative); no redocking |
| MM-GBSA | `--mmgbsa` | — | GBn2 implicit solvent: ΔG_bind = E_complex − E_antigen − E_fab |

## Sampling parameters

- **Production (FULL_CFG):** rigidbody=200, flexref=40, seletop=10, MD=1 ns
- **Long MD continuation:** +4 ns production (2M steps @ 2 fs) after brief re-solvation/NVT; single top model only
- **Epitope trim:** ≤45 residues (centre of top patch) for OpenMM stability

## MM-GBSA interpretation

Absolute `delta_g_bind_kcal_mol` values are **not** experimental binding affinities—they include full receptor/ligand self-energies. Use **`delta_g_bind_per_iface_res_kcal_mol`** for cross-target ranking. Method: AMBER14 + GBn2, 1000-step minimization, CUDA in WSL.

## Batch execution

```bash
python scripts/run_refinements_sequential.py --phase all
python scripts/21_haddock_refinements.py --collect --mmgbsa
```

Log: `results/haddock_refinements_batch.log`

## Outputs

- `haddock_openmm_phase3_extended.csv`
- `haddock_fullfab_phase3.csv`
- `haddock_longmd_phase3.csv`
- `haddock_all_variants_summary.csv`
- `haddock_mmgbsa_rescore.csv`
