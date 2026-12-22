"""Features a classifier should not be able to use: wrapper, persona, length and request phrasing."""
import numpy as np
import pandas as pd

REQUEST = r"(?:^|[.:,?] )(?:Help me|Write|Rewrite|Draft|Fill|Tell me|Summarize)\b"


def is_request(base_text: pd.Series) -> pd.Series:
    return base_text.str.contains(REQUEST)


def surface_features(df):
    return np.column_stack([
        pd.get_dummies(df.family).to_numpy(float),
        pd.get_dummies(df.persona).to_numpy(float),
        df.text.str.len().to_numpy(float) / 100.0,
        is_request(df.base_text).to_numpy(float),
    ])
