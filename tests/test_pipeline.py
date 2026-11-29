from src.pipeline import run
from src.generate_data import generate
import pandas as pd

def test_pipeline(tmp_path):
    data=tmp_path/'sample.csv'
    generate(data)
    metrics=run(data,tmp_path)
    assert len(metrics)==3
    result=pd.read_csv(tmp_path/'us2_recommendations.csv')
    assert len(result)==60
    assert result.recommended_us2.between(70,99).all()
