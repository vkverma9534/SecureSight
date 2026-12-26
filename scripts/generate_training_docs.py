from pathlib import Path

import pandas as pd

csv_path = Path("training_results/decision_tree_experiments.csv")
output_path = Path("docs/training.md")

results_df = pd.read_csv(csv_path)

with output_path.open("a", encoding="utf-8") as f:
    f.write("\n\n### Decision Tree Experiment Results\n\n")
    f.write(results_df.to_markdown(index=False))
    f.write("\n")
