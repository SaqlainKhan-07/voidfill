import pandas as pd


class BaseImputer:
    """Parent class. Every imputer in VoidFill will reuse this."""

    def fit(self, data):
        """Learn one fill value per column from the data."""
        self._check(data)
        self.fill_values_ = {}
        for col in data.columns:
            values = data[col].to_numpy(dtype=float)
            self.fill_values_[col] = self._compute(values)
        return self

    def transform(self, data):
        """Fill the gaps using the values learned in fit."""
        self._check(data)
        data = data.copy()  # never change the user's original data
        for col, fill_value in self.fill_values_.items():
            data[col] = data[col].fillna(fill_value)
        return data

    def fit_transform(self, data):
        """Learn and fill in one step."""
        self.fit(data)
        return self.transform(data)

    def _check(self, data):
        """Make sure the input is a DataFrame with only numeric columns."""
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")
        for col in data.columns:
            if not pd.api.types.is_numeric_dtype(data[col]):
                raise TypeError(f"Column '{col}' is not numeric")

    def _compute(self, values):
        """Each child class decides how to calculate its fill value."""
        raise NotImplementedError
