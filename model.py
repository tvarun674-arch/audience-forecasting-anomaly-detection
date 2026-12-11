import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_absolute_error, precision_score, recall_score, f1_score
from statsmodels.tsa.holtwinters import ExponentialSmoothing

def run(n=365, seed=42):
    if n<140:
        raise ValueError("At least 140 days required")
    rng=np.random.default_rng(seed)
    t=np.arange(n)
    y=1000+.7*t+100*np.sin(t*2*np.pi/7)+rng.normal(0,25,n)
    train,actual=y[:-56],y[-56:]
    fitted=ExponentialSmoothing(train,trend='add',seasonal='add',seasonal_periods=7).fit()
    forecast=fitted.forecast(56)
    baseline=np.resize(train[-7:],56)
    residual=train-fitted.fittedvalues
    detector=IsolationForest(contamination=.03,random_state=seed).fit(residual[14:].reshape(-1,1))
    flags=np.zeros(56,dtype=int)
    flags[[8,21,40]]=1
    observed=actual+flags*350
    predicted=(detector.predict((observed-forecast).reshape(-1,1))==-1).astype(int)
    return {'mae':mean_absolute_error(actual,forecast),'baseline_mae':mean_absolute_error(actual,baseline),'rmse':float(np.sqrt(np.mean((actual-forecast)**2))),'anomaly_precision':precision_score(flags,predicted,zero_division=0),'anomaly_recall':recall_score(flags,predicted,zero_division=0),'anomaly_f1':f1_score(flags,predicted,zero_division=0)},pd.DataFrame({'day':np.arange(n-56,n)+1,'actual':actual,'forecast':forecast,'baseline':baseline,'observed':observed,'anomaly':predicted,'injected_anomaly':flags})
