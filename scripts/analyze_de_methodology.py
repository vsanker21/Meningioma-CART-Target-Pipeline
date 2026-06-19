"""
Analyze the exact methodology used in differential expression analysis.
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Read the DE script
de_script = project_root / 'scripts' / '03_differential_expression.py'
with open(de_script, 'r', encoding='utf-8') as f:
    de_code = f.read()

print("="*80)
print("ANALYZING DIFFERENTIAL EXPRESSION METHODOLOGY")
print("="*80)

# Key sections to analyze
print("\n1. HOW ARE PATIENTS HANDLED?")
print("-" * 80)

# Check for patient_id grouping
if "groupby='patient_id'" in de_code:
    print("✓ Uses groupby='patient_id' in rank_genes_groups")
    print("  → This groups analysis by patient")

# Check what 'other_cells' contains
print("\n2. WHAT ARE 'OTHER_CELLS'?")
print("-" * 80)

if "other_cells = adata[other_mask].copy()" in de_code:
    print("✓ 'other_cells' = all cells matching control labels (dura, control, normal)")
    print("  → This includes dura/control cells from ALL patients")

# Check the comparison logic
print("\n3. COMPARISON LOGIC:")
print("-" * 80)

if "patient_meningioma = meningioma_cells[meningioma_cells.obs['patient_id'] == patient_id]" in de_code:
    print("✓ For each patient:")
    print("  - Gets that patient's meningioma cells")
    
if "other_expr = other_cells[:, gene].X" in de_code:
    print("  - Compares to ALL other_cells (dura/control from all patients)")
    print("  → NOT within-patient comparison")

print("\n4. CONCLUSION:")
print("-" * 80)
print("'Patient-aware' means:")
print("  - Analysis is performed separately for each patient")
print("  - Each patient's tumor cells are compared to pooled control/dura cells")
print("  - This is NOT within-patient analysis")
print("  - Control cells come from all patients, not just the same patient")

print("\n5. WHAT THE REVIEWER IS ASKING:")
print("-" * 80)
print("The reviewer asks if it means:")
print("  - Within-patient analysis: each patient's tumor vs that same patient's dura")
print("  → This is NOT what the code does")
print("\nThe code actually does:")
print("  - Per-patient analysis: each patient's tumor vs pooled dura from all patients")

print("\n6. RECOMMENDED CLARIFICATION:")
print("-" * 80)
print("The statement should clarify:")
print("  - 'Patient-aware' = separate DE analysis for each patient")
print("  - Tumor cells from each patient compared to pooled dura/control cells")
print("  - OR if within-patient was intended, the code needs to be changed")












