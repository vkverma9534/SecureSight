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
        from sklearn.preprocessing import LabelEncoder
        from pandas.api.types import is_string_dtype

        le = LabelEncoder()
        for col in self.data.columns:
            if is_string_dtype(self.data[col].dtype):
                mask = self.data[col].notna()
                self.data.loc[mask, col] = le.fit_transform(self.data.loc[mask, col])
        return self.data
