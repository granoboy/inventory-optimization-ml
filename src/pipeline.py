from pathlib import Path
from .preprocessing import load_samples
from .features import add_features
from .train import train
from .optimization import recommend, factory, baseline
from .evaluation import evaluate

def run(data_path='data/raw/sample_data.csv', output='reports'):
    samples, curves=load_samples(data_path)
    samples=add_features(samples)
    # Separate time slices and SKU groups; no late-slice training.
    train_set=samples[(samples.date=='2025-06-30') & (samples.sku<'SKU0240')]
    test=samples[(samples.date=='2025-12-31') & (samples.sku>='SKU0240')].copy()
    model=train(train_set)
    predictions={'factory_demo':factory(test),'baseline_demo':baseline(test),'catboost':recommend(model,test)}
    out=Path(output); out.mkdir(parents=True,exist_ok=True)
    metrics=evaluate(test,curves,predictions)
    metrics.to_csv(out/'model_comparison.csv',index=False)
    test[['sku','warehouse','date','target_otz','us2']].rename(columns={'us2':'reference_us2'}).assign(recommended_us2=predictions['catboost']).to_csv(out/'us2_recommendations.csv',index=False)
    print(f'Saved reports for {len(test)} SKU-warehouse pairs to {out}')
    return metrics

if __name__=='__main__':
    run()
