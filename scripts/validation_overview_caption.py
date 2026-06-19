"""Caption text for Figure1_Comprehensive_Overview (eight-layer validation, 3 panels)."""


def confidence_counts(df):
    vc = df["validation_confidence"].value_counts()
    bands = ["Very High", "High", "Moderate", "Low"]
    return {b: int(vc.get(b, 0)) for b in bands}, len(df)


def build_overview_caption_body(df) -> str:
    """
    Text after 'Figure N.' — (A–C) only; matches create_ultra_hd_validation_figures.py
    (per-layer min–max across full cohort; annotations = raw scores).
    """
    c, n = confidence_counts(df)
    return (
        "Eight-layer validation framework (overview). "
        f"(A) Targets per confidence band (Very High: composite score ≥0.85; High: 0.75–<0.85; "
        f"Moderate: 0.65–<0.75; Low: <0.65): "
        f"{c['Very High']} Very High, {c['High']} High, {c['Moderate']} Moderate, {c['Low']} Low "
        f"of {n} targets scored. "
        "(B) Top 20 targets by comprehensive validation score (0–1), horizontal bars coloured by confidence band; "
        "numeric labels show the composite score. "
        "(C) Eight layer-specific scores (structural accessibility, literature evidence, multi-omics concordance, "
        "immune accessibility, safety, ML CAR-T probability, conservation, network) for the 15 top-ranked targets: "
        f"cell colour scales linearly between the minimum and maximum observed for that layer across all {n} targets "
        "(cohort-relative); numbers in cells are untransformed layer scores. "
        "Composite score weights (e.g. safety emphasis) are defined in Methods."
    )
