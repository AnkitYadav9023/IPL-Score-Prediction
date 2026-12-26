from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="IPL Score Prediction", page_icon="🏏", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).parent / "ipl_score_model.pkl")


bundle = load_model()
model = bundle["model"]
preprocessor = bundle["preprocessor"]
bat_teams, bowl_teams, venues = map(
    list, preprocessor.named_transformers_["category"].categories_
)


# Use the same feature engineering as the updated training notebook.
def predict_score(bat, bowl, venue, overs, runs, wickets, recent_runs, recent_wickets):
    match = pd.DataFrame([{
        "bat_team": bat,
        "bowl_team": bowl,
        "venue": venue,
        "completed_overs": overs,
        "runs": runs,
        "wickets": wickets,
        "recent_runs": recent_runs,
        "recent_wickets": recent_wickets,
    }])
    match["balls_remaining"] = 120 - overs * 6
    match["wickets_remaining"] = 10 - wickets
    match["run_rate"] = runs / overs
    match["recent_run_rate"] = recent_runs / 5
    match["momentum"] = match["recent_run_rate"] - match["run_rate"]

    X = preprocessor.transform(match[bundle["features"]])
    remaining = max(0, float(model.predict(X)[0])) if model is not None else runs / overs * (20 - overs)
    total = runs + remaining
    radius = bundle["range_by_over"].get(overs, np.inf)
    lower = max(runs, int(np.floor(total - radius))) if np.isfinite(radius) else None
    upper = int(np.ceil(total + radius)) if np.isfinite(radius) else None
    return round(total), lower, upper


st.title("🏏 IPL Score Prediction")
st.caption("Predict a first-innings total from the current match situation.")

# Inputs are applied together only when the form is submitted.
with st.form("match_form", border=True):
    st.subheader("Match details")
    a, b = st.columns(2)
    with a:
        bat = st.selectbox("Batting team", bat_teams, index=bat_teams.index("Mumbai Indians"))
    with b:
        bowl = st.selectbox("Bowling team", bowl_teams, index=bowl_teams.index("Chennai Super Kings"))
    venue = st.selectbox("Venue", venues, index=venues.index("Wankhede Stadium"))

    st.subheader("Current innings")
    a, b, c = st.columns(3)
    with a:
        overs = st.number_input("Completed overs", 5, 19, 10, step=1)
    with b:
        runs = st.number_input("Current runs", 0, 350, 85, step=1)
    with c:
        wickets = st.number_input("Wickets lost", 0, 9, 2, step=1)

    st.subheader("Last five overs")
    a, b = st.columns(2)
    with a:
        recent_runs = st.number_input("Runs scored", 0, 350, 42, step=1)
    with b:
        recent_wickets = st.number_input("Wickets lost in last 5 overs", 0, 9, 1, step=1)
    st.caption("At 5 completed overs, recent runs and wickets are automatically set to the current totals.")

    submitted = st.form_submit_button("Predict Score", type="primary", width="stretch")

# There is no prediction on initial page load.
if submitted:
    if overs == 5:
        recent_runs, recent_wickets = runs, wickets

    if bat == bowl:
        st.error("Please select different batting and bowling teams.")
    elif recent_runs > runs:
        st.error("Last-five-over runs cannot exceed the current total.")
    elif recent_wickets > wickets:
        st.error("Last-five-over wickets cannot exceed total wickets lost.")
    else:
        predicted, lower, upper = predict_score(
            bat, bowl, venue, overs, runs, wickets, recent_runs, recent_wickets
        )
        st.subheader("Prediction result")
        current_rate = runs / overs
        recent_rate = recent_runs / 5
        remaining_rate = (predicted - runs) / (20 - overs)
        baseline = runs / overs * 20
        with st.container(border=True):
            st.caption(f"{bat} vs {bowl} · {venue}")
            a, b, c, d = st.columns(4)
            a.metric("Predicted final score", f"{predicted} runs")
            b.metric("Estimated score range", f"{lower}–{upper} runs" if lower is not None else "Unavailable")
            c.metric("Current score", f"{runs}/{wickets}")
            d.metric("Expected additional runs", predicted - runs)
            st.progress(overs / 20, text=f"{overs} / 20 overs completed · {120 - overs * 6} balls and {10 - wickets} wickets remaining")

        left, right = st.columns([1.25, 1])
        with left:
            with st.container(border=True):
                st.subheader("Final score projection")
                # A calibrated score range and two point forecasts, not a simulated timeline.
                points = pd.DataFrame({
                    "Forecast": ["ML prediction", "Run-rate baseline"],
                    "Runs": [predicted, baseline],
                    "Label": [str(predicted), str(round(baseline))]
                })
                labels = ["ML prediction", "Run-rate baseline"]
                domain = [max(0, min([runs, predicted, baseline] + ([lower] if lower is not None else [])) - 12),
                          max([predicted, baseline] + ([upper] if upper is not None else [])) + 28]
                axis = alt.X("Runs:Q", title="Final innings total (runs)", scale=alt.Scale(zero=False, domain=domain))
                y = alt.Y("Forecast:N", sort=labels, title=None)
                color = alt.Color("Forecast:N", scale=alt.Scale(domain=labels,
                                  range=["#2DD4BF", "#FBBF24"]), legend=None)
                dots = alt.Chart(points).mark_point(filled=True, size=180).encode(
                    x=axis, y=y, color=color, tooltip=["Forecast:N", alt.Tooltip("Runs:Q", format=".1f")])
                text = alt.Chart(points).mark_text(dx=12, dy=-15, align="left", fontSize=13).encode(
                    x=axis, y=y, text="Label:N", color=color)
                graph = dots + text
                if lower is not None:
                    interval = pd.DataFrame({"Forecast": ["ML prediction"], "Lower": [lower], "Upper": [upper]})
                    band = alt.Chart(interval).mark_rule(color="#38BDF8", strokeWidth=9, opacity=.60).encode(
                        x=alt.X("Lower:Q", title="Final innings total (runs)", scale=alt.Scale(zero=False, domain=domain)),
                        x2="Upper:Q", y=y,
                        tooltip=["Lower:Q", "Upper:Q"])
                    graph = band + dots + text
                st.altair_chart(graph.properties(height=165), width="stretch")
                st.caption("Blue line: estimated score range. Amber point: projection at the current run rate.")

        with right:
            with st.container(border=True):
                st.subheader("Run-rate comparison")
                rate_labels = ["Current innings", "Last five overs", "Needed for forecast"]
                rates = pd.DataFrame({"Period": rate_labels,
                                      "Runs per over": [current_rate, recent_rate, remaining_rate],
                                      "Label": [f"{v:.2f}" for v in [current_rate, recent_rate, remaining_rate]]})
                bars = alt.Chart(rates).mark_bar(cornerRadiusEnd=5).encode(
                    x=alt.X("Runs per over:Q", title="Runs per over", scale=alt.Scale(domain=[0,max(1, max(rates["Runs per over"])*1.22)])),
                    y=alt.Y("Period:N", sort=rate_labels, title=None),
                    color=alt.Color("Period:N", scale=alt.Scale(domain=rate_labels,
                                   range=["#38BDF8", "#2DD4BF", "#FBBF24"]), legend=None),
                    tooltip=["Period:N", alt.Tooltip("Runs per over:Q", format=".2f")])
                bar_labels = bars.mark_text(align="left", dx=5, fontSize=12).encode(text="Label:N")
                st.altair_chart((bars + bar_labels).properties(height=165), width="stretch")
                st.caption("Needed rate = predicted additional runs divided by remaining overs.")

        with st.container(border=True):
            st.subheader("Projected score breakdown")
            score = pd.DataFrame({"Segment": ["Runs already scored", "Expected additional runs"],
                                  "Runs": [runs, predicted - runs], "Order": [0, 1]})
            composition = alt.Chart(score).mark_bar(size=38).encode(
                x=alt.X("sum(Runs):Q", title="Runs"),
                color=alt.Color("Segment:N", scale=alt.Scale(
                    domain=["Runs already scored", "Expected additional runs"], range=["#38BDF8", "#2DD4BF"]),
                    legend=alt.Legend(orient="bottom", title=None)),
                order="Order:Q",
                tooltip=["Segment:N", "Runs:Q"])
            st.altair_chart(composition.properties(height=60), width="stretch")
            st.caption(f"{runs} scored + {predicted - runs} expected = {predicted} predicted runs.")
        st.caption("The score range has nominal 90% coverage on the historical calibration data; it is not a guaranteed result.")

st.caption("Based on historical IPL matches (2008–2017). Manual inputs; no live feed.")
