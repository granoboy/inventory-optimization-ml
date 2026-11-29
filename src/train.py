from catboost import CatBoostRegressor
from .features import FEATURES, CATEGORICAL

def train(df):
    model = CatBoostRegressor(iterations=150, depth=5, learning_rate=.08, random_seed=42,
                              verbose=False, thread_count=2, allow_writing_files=False)
    model.fit(df[FEATURES], df.us2, cat_features=CATEGORICAL)
    return model
