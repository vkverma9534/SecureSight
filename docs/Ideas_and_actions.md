## Ideas

- I do not think removing data helps instead we should train some model that work on non null data while some that do not need such data. Since some columns seems to be having no nulls anywhere throughout the dataset so we are assuming them to be non nulls in test.

- There is seemingly no numerical columns the columns with numerical data are simply label encoded categorical columns. To make things fully uniform we can change even the apparent categorical data labelencoded.

- We should make the data independent of timestamp but to preserve the seasonal nature we can divide timestamp into season, month, date_of_month, week_of_month, day_of_week and time_of_day.

- Imputation of missing data is matter of subjected models which fits best for what.

- CatBoost Encoding is a good way to go also Target Encoding can be useful. Other than these many models have their native categorical handling so we can rely on that as well (like XGBoost Classifier, CatBoost Classifier, LightGBM).

- For High Cardinality data having a long tail (many categories appear less than 10 or even less than 5 times) we can combine it into a different section (say OTHER).

- Make an entropy for each unique value of a feature to help model analyse better.

- There are only two OSVersion categories in 99% of data ('66','0') out of which much more than 50% is OSVersion '66'. We can fill other versions as 'Others' or '-1'.

- OSVersion and OSFamily are almost completely related (corr greater than 0.99), hence putting both will be exaggeration and won't help much. OSFamily can be removed from further modelling.

- AccountUpn: It's heavily skewed — 2 categories make up approximately 65–70% of the data, and only 70+2 other categories have enough occurrences to be meaningful. I'd keep those 72 categories and group the rest into OTHER. (To be frank I'd only keep 20.)

- AccountName as a column is of extremely high cardinality, not much suitable for EDA, but is correlated with AccountUpn almost 80%. Data preprocessing of it must be handled with care.

- Investigate whether dominant encoded values represent actual categories or special/default values. For example, DeviceName, Sha256 and FolderPath have one category contributing approximately 90–93% of observations. If these are placeholder values, their interpretation during preprocessing will be important.

- Use target purity alongside entropy. Entropy measures uncertainty, while purity measures the proportion of observations belonging to the dominant target class. Both can help identify informative categories.

- Category frequency should also be considered when calculating purity and entropy. A category with two observations and 100% purity is less reliable than one with thousands of observations and similar purity.

- Investigate feature interactions instead of analysing every feature independently. Some potentially useful combinations are:
  - OrgId + DetectorId
  - DetectorId + AlertTitle
  - AccountUpn + DeviceName
  - Sha256 + FileName
  - Sha256 + FolderPath
  - RegistryKey + RegistryValueName

- Distinguish between frequent, rare and completely unseen categories. A category appearing five times in training is different from one that never appeared in training.

- Investigate IncidentId overlap between training and validation sets. Multiple records belonging to the same incident in both sets could cause data leakage, depending on the prediction objective.

- Investigate temporal distribution drift. Target distributions and feature frequencies may change over months, which could affect model generalization.

- Create frequency-based features for high-cardinality columns such as OrgId, DetectorId, AlertTitle and AccountUpn. This can help models understand how frequently a particular category occurs.

- Investigate the stability of category-target relationships across different time periods. A category having high target purity overall does not necessarily mean that its relationship with the target remains stable over time.

- Investigate redundancy between other categorical features using cross-tabulations and conditional entropy. Some examples are AccountUpn–AccountName, Sha256–FileName and Sha256–FolderPath.

- Use smoothed target statistics rather than relying directly on raw category-target proportions. This will prevent categories with very few observations from receiving disproportionately strong importance.

- Compare different representations of highly skewed features rather than deciding their category thresholds arbitrarily. For example, AccountUpn can be experimented with using top 20, top 72 and its original categorical representation.
Actions
- Made chunks of data
```python
chunks = pd.read_csv(
    "drive/MyDrive/GUIDE_Train.csv",
    chunksize=800_000,
    parse_dates=["Timestamp"]
)
chunk_dict = {}

for i, chunk in enumerate(chunks):
    chunk = chunk.sort_values("Timestamp")
    chunk_dict[i] = chunk
```

- Removed columns that are not contributing to analysis (with reasons) from test as well as validation set:
  - Id – Pure row identifier
  - AlertId – Unique alert identifier
  - AccountSid – User SID
  - AccountObjectId – Azure object ID
  - NetworkMessageId – Message ID
  - OAuthApplicationId – Identifier only
- Sorted timestamp across chunks and inside chunk
```python
for k in chunk_dict:
    chunk_dict[k] = (
        chunk_dict[k]
        .sort_values("Timestamp")
        .reset_index(drop=True)
    )

sorted_chunks = sorted(
    chunk_dict.items(),
    key=lambda x: x[1]["Timestamp"].iloc[0]
)

chunk_dict = {
    i: df for i, (_, df) in enumerate(sorted_chunks)
}
```



- Created training set and validation set (by choosing the first chunk of data from test_set)
```python
for i in range(12):
    chunk_dict[i] = chunk_dict[i][input_cols + target_cols]

val_df = test_chunk_dict[0][input_cols + target_cols]
```



- Dropping duplicate rows from all chunks (Final volume for chunks: 797714, 797743, 797642, 797670, 797730, 797682, 797676, 797694, 797685, 714985, 797662, 797594)
```python
for i in range(len(chunk_dict)):
    chunk_dict[i] = chunk_dict[i].drop_duplicates()
    print(len(chunk_dict[i]))
```



Additional Actions
- Check timestamp ranges across chunks to verify that sorting chunks by their starting timestamps has resulted in globally chronological ordering.
```python
for i, df in chunk_dict.items():
    print(
        i,
        df["Timestamp"].min(),
        df["Timestamp"].max()
    )
```


- Check duplicates across chunks as well, since drop_duplicates() currently removes duplicates independently within each chunk.
```python
for i in range(len(chunk_dict)):
    for j in range(i + 1, len(chunk_dict)):
        overlap = chunk_dict[i].merge(
            chunk_dict[j],
            how="inner"
        )
        if len(overlap):
            print(i, j, len(overlap))
```



- Check the distribution of dominant encoded values in important high-cardinality columns.
```python
features = [
    "DeviceName",
    "Sha256",
    "FolderPath",
    "OSVersion"
]

for col in features:
    print(f"\n{col}")
    print(
        chunk_dict[0][col]
        .value_counts(normalize=True)
        .head(10)
    )
```


- Check IncidentId overlap between training and validation sets.
```python
train_incidents = set(
    pd.concat(
        [chunk_dict[i]["IncidentId"] for i in chunk_dict]
    ).unique()
)

val_incidents = set(val_df["IncidentId"].unique())

overlap = train_incidents.intersection(val_incidents)

print("Overlapping incidents:", len(overlap))
```



- Extract temporal features from Timestamp while retaining the original timestamp for analysis.
```python
def extract_time_features(df):
    df["season"] = (
        df["Timestamp"].dt.month % 12 // 3 + 1
    )
    df["month"] = df["Timestamp"].dt.month
    df["date_of_month"] = (
        df["Timestamp"].dt.day
    )
    df["week_of_month"] = (
        (df["Timestamp"].dt.day - 1) // 7 + 1
    )
    df["day_of_week"] = (
        df["Timestamp"].dt.dayofweek
    )
    df["time_of_day"] = (
        df["Timestamp"].dt.hour
    )
    return df
```



- Create category-frequency features using training data only.
```python
frequency_features = [
    "OrgId",
    "DetectorId",
    "AlertTitle",
    "AccountUpn"
]

for col in frequency_features:
    freq = train_df[col].value_counts()

    train_df[f"{col}_frequency"] = (
        train_df[col].map(freq)
    )

    val_df[f"{col}_frequency"] = (
        val_df[col].map(freq).fillna(0)
    )
```



- Calculate category-level target entropy and purity using all three IncidentGrade classes.
```python
def calculate_category_statistics(df, feature, target):
    result = (
        df.groupby(feature)[target]
        .value_counts()
        .unstack(fill_value=0)
    )

    result["total_count"] = result.sum(axis=1)

    probabilities = result.div(
        result["total_count"], axis=0
    )

    result["entropy"] = -(
        probabilities *
        np.log2(probabilities.replace(0, np.nan))
    ).sum(axis=1)

    result["purity"] = probabilities.max(axis=1)

    return result
```


- Compare AccountUpn representations using top 20, top 72 and original categorical values, evaluating each on the same validation set.
- Create an unseen-category indicator for important categorical columns during validation and testing.
- Investigate monthly target distribution to identify possible temporal drift.
```python
df["month"] = df["Timestamp"].dt.to_period("M")

monthly_target = pd.crosstab(
    df["month"],
    df["IncidentGrade"],
    normalize="index"
)

monthly_target.plot(
    kind="line",
    figsize=(12, 5)
)
```



- Compare AccountName and AccountUpn independently and together to determine whether both contribute useful information.
- Investigate feature interactions using cross-tabulations and conditional target distributions.
- Prepare separate preprocessing pipelines for models with native categorical handling and models requiring explicit encoding.