# Computational Protocol: Addressing Structural Docking Limitations

## 1. Post-MD caprieval NaN (no co-crystal reference)

**Problem:** CAPRI metrics require a reference complex; without it, HADDOCK score/DockQ/Fnat are undefined or misleading post-MD.

**Best computational approach:**
| Metric | Tool | Rationale |
|--------|------|-----------|
| HADDOCK score (flexref) | HADDOCK3 caprieval step 5 | Valid within restrained docking; rank models relatively |
| Interface BSA & contacts | `22_reference_independent_docking_metrics.py` | Geometry without reference |
| Epitope Cα RMSD (flexref→MD) | Script 22 | Conformational stability of patch |
| Restraint satisfaction | HADDOCK `air` energy in capri_ss.tsv | Did epitope stay near binder under restraints? |
| Negative control | Dock epitope against unrelated scaffold (e.g. ubiquitin) | Specificity filter |

**Do not report:** Post-MD Fnat/DockQ as validation.

## 2. Fnat/DockQ = 1.0 without reference

**Problem:** Self-referential when no experimental interface exists.

**Best approach:**
- Replace with **reference-independent interface metrics** (contacts, H-bonds, BSA proxy).
- Use **PRODIGY** or **DockQ only when** a homologous co-crystal exists (e.g. CD9 tetraspanin–antibody PDB if available).
- Report **epitope solvent exposure** pre/post MD (Module 17 SASA).

## 3. 7JIC heavy chain only (generic surrogate)

**Problem:** Anti-CD19 Fab H chain is not target-specific; measures geometric compatibility only.

**Tiered computational strategy:**
1. **Tier A (done):** H-chain surrogate — feasibility screen.
2. **Tier B (prepared):** Full Fab H+L in `data/haddock_runs/{GENE}_fullFab/` — run `18_haddock_openmm_phase3_full.py` with full Fab config.
3. **Tier C:** Multiple scaffolds (7JIC, other clinical Fab frameworks) — consensus epitope accessibility.
4. **Tier D:** **AbMPNN / ImmuneBuilder** generate target-specific scFv models for top 3 targets.

**Manuscript language:** "structural feasibility screen," not "predicted binding affinity."

## 4. ~1 ns MD + AlphaFold/glycosylation caveats

| Limitation | Computational remedy |
|------------|---------------------|
| Short MD | Extend to 10–50 ns; 3 replica MD; report RMSD plateau |
| AlphaFold static model | MD relaxation; compare epitope SASA AF vs post-MD |
| Missing glycans | GlycoShape / pdb2glycan for predicted N-linked sites; steric occlusion score |
| TM orientation | OPM database orientation; embed in POPC bilayer (OpenMM) for TM targets |
| Low pLDDT epitope (e.g. EVI2A) | Flag `mean_plddt_epitope < 70` as low-confidence; down-weight in composite score |

## Recommended scoring hierarchy (publication)

```
structural_evidence_score =
  0.30 × conformation_score (Module 17)
+ 0.25 × haddock_rank_norm (flexref, within cohort)
+ 0.20 × interface_contact_norm (script 22)
+ 0.15 × epitope_stability (1 - normalized epitope RMSD post-MD)
+ 0.10 × docking_readiness_ordinal
```

Penalize: ECD=0, epitope pLDDT < 60, negative-control docking score > target.
