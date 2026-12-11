import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, precision_score
from statsmodels.tsa.holtwinters import ExponentialSmoothing

def run(n=365, seed=42):
    rng=np.random.default_rng(seed)
    t=np.arange(n)
    y=1000+.7*t+100*np.sin(t*2*np.pi/7)+rng.normal(0,25,n)
    train,actual=y[:-56],y[-56:]
    forecast=ExponentialSmoothing(train,trend='add',seasonal='add',seasonal_periods=7).fit().forecast(56)
    baseline=np.resize(train[-7:],56)
    residual=train[7:]-train[:-7]
    detector=IsolationForest(contamination=.03,random_state=seed).fit(residual.reshape(-1,1))
    flags=np.zeros(56,dtype=int)
    flags[[8,21,40]]=1
    observed=actual+flags*350
    predicted=(detector.predict((observed-forecast).reshape(-1,1))==-1).astype(int)
    return {'mae':mean_absolute_error(actual,forecast),'baseline_mae':mean_absolute_error(actual,baseline),'rmse':float(np.sqrt(np.mean((actual-forecast)**2))),'anomaly_precision':precision_score(flags,predicted,zero_division=0)},pd.DataFrame({'actual':actual,'forecast':forecast,'observed':observed,'anomaly':predicted})
