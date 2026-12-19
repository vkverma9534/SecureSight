import numpy as np
import pandas as pd


class CentralPreprocessing:
    def __init__(self, data):
        self.data = data.copy()

    def labelencode(self):
        """
        this is intended to change the apparent categorical columns
        into labelencoded columns so that it is uniform with other columns
        which are categorical but are already labelencoded. This is to ensure
        that the model can handle all categorical columns uniformly.
        """
        from pandas.api.types import is_string_dtype
        from sklearn.preprocessing import LabelEncoder

        le = LabelEncoder()
        for col in self.data.columns:
            if is_string_dtype(self.data[col].dtype):
                mask = self.data[col].notna()
                self.data.loc[mask, col] = le.fit_transform(self.data.loc[mask, col])
        return self.data

    def get_information_from_timestamp(self, timestamp_column):
        """
        extracts information from a timestamp column and adds new columns
        to the DataFrame.

        creates columns for year, month, date_of_month, hour, day_of_week.
        """
        self.data[timestamp_column] = pd.to_datetime(self.data[timestamp_column])
        self.data["year"] = self.data[timestamp_column].dt.year
        self.data["month"] = self.data[timestamp_column].dt.month
        self.data["date_of_month"] = self.data[timestamp_column].dt.day
        self.data["day_of_week"] = self.data[timestamp_column].dt.dayofweek
        self.data["hour"] = self.data[timestamp_column].dt.hour
        self.data.drop(columns=[timestamp_column], inplace=True)
        return self.data

    def frequency_encoding(
        self, column, category_coverage_threshold=None, min_category_frequency=None
    ):
        """
        Groups infrequent categories based on their cumulative frequency coverage
        and minimum occurrence threshold to reduce high cardinality and sparsity.
        """
        if category_coverage_threshold is None:
            category_coverage_threshold = 0.95
        if min_category_frequency is None:
            min_category_frequency = 10

        df = self.data.copy()

        frequencies = df[column].value_counts()
        cumulative_frequency = frequencies.cumsum()

        retained = frequencies.index[
            (
                cumulative_frequency.shift(fill_value=0)
                < category_coverage_threshold * frequencies.sum()
            )
            & (frequencies >= min_category_frequency)
        ]

        df[column] = np.where(
            df[column].isna(),
            np.nan,
            np.where(df[column].isin(retained), df[column], -1),
        )

        return df

    def remove_OSFamily_column(self):
        """
        Removes the 'OSFamily' column from the DataFrame if it exists.
        """
        if "OSFamily" in self.data.columns:
            self.data.drop(columns=["OSFamily"], inplace=True)
        return self.data
