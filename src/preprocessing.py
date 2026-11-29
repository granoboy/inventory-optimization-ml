import pandas as pd

def load_samples(path):
    curves = pd.read_csv(path)
    keys = ['sku','warehouse','date']
    curves['distance'] = (curves.otz-curves.target_otz).abs()
    samples = curves.loc[curves.groupby(keys).distance.idxmin()].copy()
    return samples, curves
