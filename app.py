import streamlit as st
from model import run

st.set_page_config(page_title="Audience Forecasting",layout="wide")
st.title("Audience Forecasting & Anomaly Detection")
st.caption("Synthetic daily audience data | 56-day holdout")
n=st.slider("Total days",140,730,365,5)
seed=st.number_input("Random seed",min_value=0,max_value=100000,value=42)
if st.button("Run analysis"):
    with st.spinner("Fitting seasonal model and anomaly detector..."):
        st.session_state.results=run(n=n,seed=int(seed))
if "results" in st.session_state:
    m,t=st.session_state.results
    for col,key in zip(st.columns(3),["mae","baseline_mae","rmse"]):
        col.metric(key.replace("_"," ").upper(),f"{m[key]:.2f}")
    for col,key in zip(st.columns(3),["anomaly_precision","anomaly_recall","anomaly_f1"]):
        col.metric(key.replace("_"," ").title(),f"{m[key]:.1%}")
    st.subheader("Forecast versus actual and seasonal baseline")
    st.line_chart(t.set_index("day")[["actual","forecast","baseline"]])
    st.subheader("Observed audience and detected anomalies")
    plot=t.assign(detected=t.observed.where(t.anomaly==1))
    st.line_chart(plot.set_index("day")[["observed","forecast"]])
    st.scatter_chart(plot.dropna(subset=["detected"]),x="day",y="detected")
    st.dataframe(t)
    st.download_button("Download results",t.to_csv(index=False),"forecast_results.csv","text/csv")
    st.caption("Anomalies are injected into synthetic holdout observations; forecast errors use the clean holdout.")
