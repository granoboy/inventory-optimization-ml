import pandas as pd

def evaluate(samples, curves, predictions):
    keys=['sku','warehouse','date']
    result=[]
    for name, values in predictions.items():
        tmp=samples[keys+['us2','target_otz']].rename(columns={'us2':'reference_us2'}).assign(us2=values)
        tmp=tmp.merge(curves[keys+['us2','otz']],on=keys+['us2'],validate='one_to_one')
        error=(tmp.us2-tmp.reference_us2).abs()
        result.append(dict(method=name, mae_us2_pp=error.mean(), within_1pp_pct=100*(error<=1).mean(),
                           otz_error_pct=100*((tmp.otz-tmp.target_otz).abs()/tmp.target_otz).mean()))
    return pd.DataFrame(result)
