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
        return self.data
