### Decision Tree Models
- The training was based on taking snapshots of 100000 rows from each chunks sampled randomly.

- Hyperparameters were chosen from a grid of fixed tuning values selected randomly using `ParameterSampler`.

```python
param_grid = {
    "criterion": ["gini", "entropy", "log_loss"],
    "max_depth": [5, 10, 15, 20, 30, None],
    "min_samples_split": [2, 10, 25, 50, 100],
    "min_samples_leaf": [1, 5, 10, 25, 50],
    "max_features": ["sqrt", "log2", None],
    "class_weight": [None, "balanced"],
    "splitter": ["best", "random"],
    "ccp_alpha": [0.0, 0.0001, 0.001, 0.01]
}

configs = list(ParameterSampler(
    param_grid,
    n_iter=100,
    random_state=42
))
```

- Preprocessing other than `CentralPreprocessing` was only for imputing which was seleceted randomly from mode (most common), -1 pointing to infrequent elements in labelencoded columns and -2 as dedicated value specially for nulls.

```python
preprocessing_configs = [
    {
        "name": "baseline",
        "fill_value": -1
    },
    {
        "name": "fill_mode",
        "fill_value": "mode"
    },
    {
        "name": "fill_value",
        "fill_value": -2
    }
]
```

- Several dependencies were used:

```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import ParameterSampler
import time
import numpy as np
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    f1_score,
    precision_score,
    balanced_accuracy_score,
    accuracy_score
)
import joblib
import random
```

- Final Training method:

```python
results = []
preprocessing_configs = [
    {
        "name": "baseline",
        "fill_value": -1
    },
    {
        "name": "fill_mode",
        "fill_value": "mode"
    },
    {
        "name": "fill_value",
        "fill_value": -2
    }
]

for _, params in enumerate(configs):
    sampled_chunks = []

    for i in chunk_dict:
        df = chunk_dict[i]

        sampled_chunks.append(
            df.sample(n=100000, random_state=random.randint(0, 100000))[input_cols + ["IncidentGrade"]]
        )

    data = pd.concat(sampled_chunks, ignore_index=True)
    # 2. Central preprocessing
    central = CentralPreprocessing(data)

    data = central.get_information_from_timestamp("Timestamp")
    data = central.remove_OSFamily_column()
    central.data = data

    data = central.labelencode()

    data = data.dropna(subset=["IncidentGrade"])

    X = data.drop(columns=["IncidentGrade"])
    y = data["IncidentGrade"].astype("int64")


    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    X_train_p = X_train.copy()
    X_val_p = X_val.copy()
    prep=random.choice(preprocessing_configs)
    if prep["fill_value"] == "mode":
        fill_values = X_train_p.mode().iloc[0]

        X_train_p = X_train_p.fillna(fill_values)
        X_val_p = X_val_p.fillna(fill_values)

    else:
        X_train_p = X_train_p.fillna(prep["fill_value"])
        X_val_p = X_val_p.fillna(prep["fill_value"])

    X_train_p = X_train_p.replace([np.inf, -np.inf], np.nan).fillna(-1)
    X_val_p = X_val_p.replace([np.inf, -np.inf], np.nan).fillna(-1)
    model = DecisionTreeClassifier(
        **params,
        random_state=random.randint(0, 100000)
    )

    start = time.time()

    model.fit(X_train_p, y_train)

    train_time = time.time() - start

    predictions = model.predict(X_val_p)
    experiment_id = len(results) + 1
    model_path = f"drive/MyDrive/decision_tree_models/model_{experiment_id}.joblib"

    joblib.dump(model, model_path)
    results.append({
        "experiment": len(results) + 1,
        "model": "DecisionTreeClassifier",
        "hyperparameters": params.copy(),
        "preprocessing": prep.copy(),

        "macro_f1": f1_score(
            y_val, predictions,
            average="macro",
            zero_division=0
        ),

        "macro_precision": precision_score(
            y_val, predictions,
            average="macro",
            zero_division=0
        ),

        "weighted_precision": precision_score(
            y_val, predictions,
            average="weighted",
            zero_division=0
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y_val, predictions
        ),

        "accuracy": accuracy_score(
            y_val, predictions
        ),

        "training_time": train_time,
        "model_path": model_path,
        "model": model
    })

    print(
        f"Experiment {len(results)}/{len(configs)} | "
        f"Macro F1: {results[-1]['macro_f1']:.4f} | "
        f"Time: {train_time:.2f}s"
    )

# 8. Rank results
results_df 
```

from pathlib import Path

output_path = Path("docs/training.md")

with output_path.open("a", encoding="utf-8") as f:
    f.write("\n\n### Decision Tree Experiment Results\n\n")
    f.write(results_df.to_markdown(index=False))
    f.write("\n")