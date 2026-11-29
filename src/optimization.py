import numpy as np
from .features import FEATURES

def recommend(model, df):
    return np.clip(np.rint(model.predict(df[FEATURES])),70,99).astype(int)

def factory(df):
    return df.abc.map({'A':99,'B':95,'C':90}).to_numpy()

def baseline(df):
    # Simplified expert approximation, not the actual corporate baseline.
    return np.clip(np.rint(70+(df.target_otz-df.avg_stock)/(2*df.daily_sales)),70,99).astype(int)
