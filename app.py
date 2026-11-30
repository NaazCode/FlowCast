
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px


# ============================================================
# FLOWCAST - SMART TRAFFIC FLOW PREDICTION SYSTEM
# ============================================================

st.set_page_config(
    page_title="FlowCast | Smart Traffic Analytics",
    page_icon="🚦",
    layout="wide"
)


# ------------------------------------------------------------
# 1. CUSTOM STYLING
# ------------------------------------------------------------

st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
.block-container {
    padding-top: 1.5rem;
}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------
# 2. LOAD DATA AND MODELS
# ------------------------------------------------------------

@st.cache_data
def load_data():

    data = pd.read_csv("outputs/flowcast_features.csv")

    data["timestamp"] = pd.to_datetime(
        data["date"].astype(str) + " " + data["time"].astype(str),
        errors="coerce"
    )

    data = data.dropna(
        subset=["timestamp", "road_id"]
    ).copy()

    return data.sort_values("timestamp")


@st.cache_resource
def load_models():

    return {
        "traffic": joblib.load("models/traffic_volume_model.pkl"),
        "congestion": joblib.load("models/congestion_model.pkl"),
        "travel_time": joblib.load("models/travel_time_model.pkl"),
        "accident": joblib.load("models/accident_risk_model.pkl")
    }


@st.cache_data
def load_feature_information():

    feature_columns = pd.read_csv(
        "outputs/ml/X_train.csv",
        nrows=0
    ).columns.tolist()

    training_features = pd.read_csv(
        "outputs/ml/X_train.csv"
    )

    medians = training_features.median().fillna(0)

    return feature_columns, medians


try:

    df = load_data()
    models = load_models()

    feature_columns, feature_medians = load_feature_information()

except Exception as error:

    st.error("Unable to load FlowCast files.")
    st.exception(error)
    st.stop()


# ------------------------------------------------------------
# 3. HEADER
# ------------------------------------------------------------

st.title("🚦 FlowCast")
st.subheader("Smart Traffic Flow Prediction System")

st.markdown(
    "An intelligent traffic analytics platform for traffic "
    "volume forecasting, congestion classification, travel "
    "time estimation and accident count prediction."
)

st.divider()


# ------------------------------------------------------------
# 4. SIDEBAR FILTERS
# ------------------------------------------------------------

st.sidebar.title("⚙️ Dashboard Filters")

roads = sorted(
    df["road_id"].dropna().unique().tolist()
)

selected_road = st.sidebar.selectbox(
    "Select Road",
    roads
)

road_data = df[
    df["road_id"] == selected_road
].copy()

available_dates = sorted(
    road_data["timestamp"].dt.date.unique().tolist()
)

selected_date = st.sidebar.selectbox(
    "Select Date",
    available_dates,
    index=len(available_dates) - 1
)

date_data = road_data[
    road_data["timestamp"].dt.date == selected_date
].copy()

available_times = sorted(
    date_data["timestamp"].dt.strftime("%H:%M").unique().tolist()
)

selected_time = st.sidebar.selectbox(
    "Select Time",
    available_times
)

selected_row = date_data[
    date_data["timestamp"].dt.strftime("%H:%M") == selected_time
].iloc[0]

st.sidebar.divider()

st.sidebar.info(
    "Select a road, date and time to view predictions."
)


# ------------------------------------------------------------
# 5. PREPARE MODEL INPUT
# ------------------------------------------------------------

input_data = pd.DataFrame(
    [selected_row[feature_columns].to_dict()],
    columns=feature_columns
)

input_data = input_data.apply(
    pd.to_numeric,
    errors="coerce"
)

input_data = input_data.fillna(feature_medians)


# ------------------------------------------------------------
# 6. GENERATE PREDICTIONS
# ------------------------------------------------------------

traffic_prediction = float(
    models["traffic"].predict(input_data)[0]
)

congestion_prediction = models["congestion"].predict(
    input_data
)[0]

travel_time_prediction = float(
    models["travel_time"].predict(input_data)[0]
)

accident_prediction = float(
    models["accident"].predict(input_data)[0]
)

accident_prediction = max(0, accident_prediction)


# ------------------------------------------------------------
# 7. TRAFFIC PREDICTION OVERVIEW
# ------------------------------------------------------------

st.header("📊 Traffic Prediction Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Predicted Traffic Volume",
        f"{traffic_prediction:,.0f}"
    )

with col2:
    st.metric(
        "Congestion Level",
        str(congestion_prediction)
    )

with col3:
    st.metric(
        "Estimated Travel Time",
        f"{travel_time_prediction:.2f} min"
    )

with col4:
    st.metric(
        "Estimated Accident Count",
        f"{accident_prediction:.3f}"
    )

st.caption(
    "Predictions represent the next 30-minute target where applicable."
)

st.divider()


# ------------------------------------------------------------
# 8. SELECTED ROAD INFORMATION
# ------------------------------------------------------------

st.header("🛣️ Selected Road Information")

info1, info2, info3, info4 = st.columns(4)

with info1:
    st.metric("Road", str(selected_road))

with info2:
    st.metric(
        "Observed Traffic Volume",
        f"{selected_row.get('traffic_volume', 0):,.0f}"
    )

with info3:
    st.metric(
        "Average Speed",
        f"{selected_row.get('avg_speed', 0):.2f}"
    )

with info4:
    st.metric(
        "Observed Congestion",
        str(selected_row.get("congestion_level", "N/A"))
    )

st.divider()


# ------------------------------------------------------------
# 9. TRAFFIC VOLUME TRENDS
# ------------------------------------------------------------

st.header("📈 Traffic Volume Trends")

trend_data = date_data.sort_values("timestamp")

fig = px.line(
    trend_data,
    x="timestamp",
    y="traffic_volume",
    title=f"Traffic Volume - {selected_road}",
    markers=True,
    labels={
        "timestamp": "Time",
        "traffic_volume": "Traffic Volume"
    }
)

fig.update_layout(
    template="plotly_white",
    height=400
)

st.plotly_chart(
    fig,
    use_container_width=True
)


# ------------------------------------------------------------
# 10. SPEED AND CONGESTION ANALYSIS
# ------------------------------------------------------------

st.header("🚗 Traffic Analysis")

chart1, chart2 = st.columns(2)

with chart1:

    speed_fig = px.line(
        trend_data,
        x="timestamp",
        y="avg_speed",
        title="Average Vehicle Speed",
        markers=True
    )

    speed_fig.update_layout(
        template="plotly_white",
        height=350
    )

    st.plotly_chart(
        speed_fig,
        use_container_width=True
    )


with chart2:

    congestion_counts = (
        trend_data["congestion_level"]
        .value_counts()
        .reset_index()
    )

    congestion_counts.columns = [
        "Congestion Level",
        "Count"
    ]

    congestion_fig = px.bar(
        congestion_counts,
        x="Congestion Level",
        y="Count",
        title="Congestion Distribution",
        color="Congestion Level"
    )

    congestion_fig.update_layout(
        template="plotly_white",
        height=350
    )

    st.plotly_chart(
        congestion_fig,
        use_container_width=True
    )


# ------------------------------------------------------------
# 11. CLASSICAL ML MODEL PERFORMANCE
# ------------------------------------------------------------

st.divider()

st.header("🤖 Classical Machine Learning Performance")

performance_data = pd.DataFrame({

    "Prediction Task": [
        "Traffic Volume",
        "Congestion",
        "Travel Time",
        "Accident Count"
    ],

    "Algorithm": [
        "HistGradientBoosting Regressor",
        "HistGradientBoosting Classifier",
        "HistGradientBoosting Regressor",
        "HistGradientBoosting Regressor"
    ],

    "Performance": [
        "R² = 0.9569",
        "Accuracy = 87.34%",
        "R² = 0.8246",
        "R² = 0.0015"
    ]
})

st.dataframe(
    performance_data,
    use_container_width=True,
    hide_index=True
)

st.warning(
    "The accident count model has limited predictive performance "
    "because accident observations are highly imbalanced."
)


# ------------------------------------------------------------
# 12. ML VS DEEP LEARNING COMPARISON
# ------------------------------------------------------------

st.divider()

st.header("🧠 Machine Learning vs Deep Learning")

comparison_data = pd.DataFrame({

    "Model": [
        "HistGradientBoosting",
        "LSTM",
        "GRU"
    ],

    "Model Type": [
        "Classical ML",
        "Deep Learning",
        "Deep Learning"
    ],

    "MAE": [
        40.7370,
        230.1266,
        44.6265
    ],

    "RMSE": [
        59.2158,
        285.4769,
        63.6823
    ],

    "R2 Score": [
        0.956866,
        -0.0027,
        0.950016
    ]
})

st.subheader("Traffic Volume Prediction Comparison")

st.dataframe(
    comparison_data,
    use_container_width=True,
    hide_index=True
)

metric_choice = st.selectbox(
    "Select Performance Metric",
    ["MAE", "RMSE", "R2 Score"]
)

comparison_chart = px.bar(
    comparison_data,
    x="Model",
    y=metric_choice,
    color="Model",
    title=f"{metric_choice} Comparison",
    text_auto=".4f"
)

comparison_chart.update_layout(
    template="plotly_white",
    height=400,
    showlegend=False
)

st.plotly_chart(
    comparison_chart,
    use_container_width=True
)

st.info(
    "HistGradientBoosting achieved the best reported scores. "
    "LSTM and GRU sequence coverage may differ from the classical "
    "ML test set, so this comparison is preliminary."
)


# ------------------------------------------------------------
# 13. DATASET PREVIEW
# ------------------------------------------------------------

st.divider()

st.header("🗂️ Traffic Dataset Preview")

if st.checkbox("Show Dataset"):

    st.dataframe(
        df.head(100),
        use_container_width=True
    )

    st.caption(
        f"Total Records: {len(df):,} | "
        f"Total Features: {len(df.columns)}"
    )


# ------------------------------------------------------------
# 14. FOOTER
# ------------------------------------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:15px;">
        <h4>🚦 FlowCast - Smart Traffic Flow Prediction System</h4>
        <p>Machine Learning | Deep Learning | Traffic Analytics</p>
        <p>Developed as an Academic Project</p>
    </div>
    """,
    unsafe_allow_html=True
)
