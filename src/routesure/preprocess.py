"""
Turn the feature table into numbers the model can use.

Every rule (fill-in medians, dummy columns, mean/std for scaling) is LEARNED
ON TRAIN ONLY in fit(), then reused unchanged on any later data in transform().
This is what stops the test set from influencing the preparation.
"""
import pandas as pd
from sklearn.preprocessing import StandardScaler

from routesure.features import NUMERIC_FEATURES, FLAG_FEATURES, CATEGORICAL_FEATURES


class Preprocessor:
    def fit(self, train):
        self.medians = train[NUMERIC_FEATURES].median()                 # 1) blanks -> train median
        numeric = train[NUMERIC_FEATURES].fillna(self.medians)
        self.scaler = StandardScaler().fit(numeric)                     # 2) mean/std from train
        dummies = pd.get_dummies(train[CATEGORICAL_FEATURES], drop_first=True)
        self.dummy_columns = list(dummies.columns)                      # 3) remember train's categories
        return self

    def transform(self, df):
        numeric = df[NUMERIC_FEATURES].fillna(self.medians)
        numeric = pd.DataFrame(self.scaler.transform(numeric), columns=NUMERIC_FEATURES, index=df.index)
        # categories never seen in train become all-zero columns
        dummies = pd.get_dummies(df[CATEGORICAL_FEATURES], drop_first=True).reindex(columns=self.dummy_columns, fill_value=0)
        return pd.concat([numeric, df[FLAG_FEATURES], dummies], axis=1).astype(float)
