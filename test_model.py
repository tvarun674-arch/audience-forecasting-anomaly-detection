import numpy as np
import pandas as pd
from model import run
from streamlit.testing.v1 import AppTest

def test_forecast():
    m,t=run()
    assert len(t)==56
    assert np.isfinite(t.to_numpy()).all()
    assert 0<m["mae"]<m["baseline_mae"]
    assert m["rmse"]>=m["mae"]
    assert t.injected_anomaly.sum()==3
    assert m["anomaly_recall"]>=2/3
    assert 0<m["anomaly_precision"]<=1
    assert 0<m["anomaly_f1"]<=1

def test_reproducibility():
    a,x=run(seed=42)
    b,y=run(seed=42)
    pd.testing.assert_frame_equal(x,y)
    for key in a:
        assert np.isclose(a[key],b[key])

def test_dashboard():
    app=AppTest.from_file("app.py",default_timeout=120).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert len(app.metric)==6
    assert len(app.dataframe)==1
