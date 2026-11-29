import numpy as np
import pandas as pd
from pathlib import Path

def generate(path):
    rng = np.random.default_rng(42)
    rows = []
    for i in range(300):
        sales = rng.uniform(0.5, 20)
        cv = rng.uniform(0.2, 2)
        period = int(rng.choice([7, 14, 21, 30]))
        extra = int(rng.integers(4, 23))
        for date in ['2025-06-30', '2025-12-31']:
            mean = sales * rng.uniform(.9, 1.1)
            base = mean * (period + extra + 10)
            slope = mean * (1 + cv)
            target = base + slope * rng.uniform(0, 29)
            for us2 in range(70, 100):
                rows.append(dict(sku=f'SKU{i:04}', warehouse=['NNM','APR','SAM','SPB'][i%4], date=date,
                    daily_sales=mean, sales_cv=cv, zero_sales_share=min(.8, cv/3),
                    avg_stock=base, shortage_share=.05*cv, order_period=period, extra_stock_days=extra,
                    analysis_days=90, abc='ABC'[i%3], xyz='XYZ'[(i//3)%3], target_otz=target,
                    us2=us2, otz=base+slope*(us2-70)))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path,index=False)

if __name__ == '__main__':
    generate('data/raw/sample_data.csv')
