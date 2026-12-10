"""Write a readable metrics table and matched validation ablations."""


def write_report(directory, scores, winner):
    validation = scores.loc[scores["split"] == "val"]
    trees = validation.loc[~validation["model"].isin(("Ridge", "Training median"))]
    row = trees.loc[trees["experiment"].eq(str(winner))].iloc[0]
    baseline = validation.loc[validation["model"].eq("Training median")].iloc[0]
    ridge = validation.loc[validation["model"].eq("Ridge")].sort_values("mae_days").iloc[0]
    test = scores.loc[scores["split"] == "test"].set_index("experiment")
    lines = [
        "# Tree regression comparison",
        "",
        f"Experiment {winner}, {row.model} with {row.text_representation}"
        f" and {'structured features' if row.structured_features else 'text only'}, "
        f"had the lowest tree validation MAE ({row.mae_days:.3f} days). "
        f"The training median scored {baseline.mae_days:.3f} days and "
        f"{ridge.text_representation} Ridge scored {ridge.mae_days:.3f} days.",
        "",
        f"On the holdout, experiment {winner} scored "
        f"{test.at[str(winner), 'mae_days']:.3f} MAE days. "
        f"The training median scored {test.at['Baseline', 'mae_days']:.3f} MAE days.",
        "",
        "## Metrics",
        "",
        "| Experiment | Model | Text representation | Structured features | Split | MAE (days) | RMSE (days) | R² |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: |",
    ]
    names = {"train": "Training", "val": "Validation", "test": "Test"}
    for item in scores.itertuples():
        lines.append(f"| {item.experiment} | {item.model} | {item.text_representation} | "
                     f"{'Yes' if item.structured_features else 'No'} | {names[item.split]} | "
                     f"{item.mae_days:.3f} | {item.rmse_days:.3f} | {item.r2:.4f} |")
    lines.extend((
        "", "## Matched validation comparisons", "",
        "Differences are in MAE days. Negative values indicate an improvement.",
        "", "| Model | Structured added to MiniLM | Structured added to hybrid | "
        "TF-IDF added to text only | TF-IDF added with structured |",
        "| --- | ---: | ---: | ---: | ---: |",
    ))
    for family, group in trees.groupby("model", sort=False):
        mae = group.set_index(["text_representation", "structured_features"])["mae_days"]
        minilm, minilm_structured = mae["MiniLM", False], mae["MiniLM", True]
        hybrid, hybrid_structured = mae["TF-IDF + MiniLM", False], mae["TF-IDF + MiniLM", True]
        lines.append(f"| {family} | {minilm_structured - minilm:+.3f} | "
                     f"{hybrid_structured - hybrid:+.3f} | {hybrid - minilm:+.3f} | "
                     f"{hybrid_structured - minilm_structured:+.3f} |")
    lines.extend((
        "", "## Plots", "",
        "- [Validation MAE](plots/mae_comparison.png) · [Validation RMSE](plots/rmse_comparison.png) · "
        "[Validation R²](plots/r2_comparison.png)",
        "- [Text only vs. text and structured features](plots/text_vs_combined.png)",
        "- [Holdout actual vs. predicted](plots/actual_vs_predicted.png) · "
        "[Holdout residual distribution](plots/residual_distribution.png)",
        "- [Validation feature importance](plots/feature_importance.png)", "",
    ))
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")
