from pathlib import Path

import pandas as pd

csv_path = Path("training_results/decision_tree_experiments.csv")
output_path = Path("docs/training.md")

results_df = pd.read_csv(csv_path)

content = output_path.read_text(encoding="utf-8")

start_marker = "<!-- RESULTS_START -->"
end_marker = "<!-- RESULTS_END -->"

table = results_df.to_markdown(index=False)

replacement = f"{start_marker}\n\n{table}\n\n{end_marker}"

content = content.replace(
    f"{start_marker}\n\n{end_marker}",
    replacement,
)

output_path.write_text(content, encoding="utf-8")
