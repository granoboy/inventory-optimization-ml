FEATURES = ['warehouse','daily_sales','sales_cv','zero_sales_share','avg_stock','shortage_share',
            'order_period','extra_stock_days','analysis_days','abc','xyz','target_otz','target_coverage']
CATEGORICAL = ['warehouse','abc','xyz']

def add_features(df):
    return df.assign(target_coverage=df.target_otz/df.daily_sales)
