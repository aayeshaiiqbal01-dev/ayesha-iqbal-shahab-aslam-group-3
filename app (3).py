import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Stroke Prediction | Results Dashboard", page_icon="🫀", layout="wide")

# Results below are transcribed from the supplied project notebook.
CV_RESULTS = pd.DataFrame({
    "Model": ["Logistic Regression", "Decision Tree", "Random Forest"],
    "Accuracy": [0.7397, 0.9202, 0.9507],
    "Precision": [0.1341, 0.1543, 0.2000],
    "Recall": [0.7949, 0.1445, 0.0040],
    "F1": [0.2295, 0.1489, 0.0078],
})
TEST_RESULTS = pd.DataFrame({
    "Model": ["Logistic Regression", "Decision Tree", "Random Forest"],
    "Accuracy": [0.7456, 0.9325, 0.9491],
    "Precision": [0.1379, 0.1935, 0.0000],
    "Recall": [0.8000, 0.1200, 0.0000],
    "F1": [0.2353, 0.1481, 0.0000],
    "ROC-AUC": [0.8437, 0.5471, 0.7779],
})
SPLIT_RESULTS = pd.DataFrame({
    "Model": ["Logistic Regression", "Decision Tree", "Random Forest"],
    "F1 Mean": [0.2330, 0.1120, 0.0000],
    "Recall Mean": [0.8060, 0.1100, 0.0000],
})
SMOTE_RESULTS = pd.DataFrame({
    "Model": ["Logistic Regression", "Logistic Regression", "Decision Tree", "Decision Tree", "Random Forest", "Random Forest"],
    "Method": ["Baseline", "SMOTENC", "Baseline", "SMOTENC", "Baseline", "SMOTENC"],
    "F1": [0.2353, 0.2175, 0.1609, 0.0828, 0.0000, 0.1504],
    "Recall": [0.80, 0.72, 0.14, 0.12, 0.00, 0.20],
})
THRESHOLD_RESULTS = pd.DataFrame({
    "Threshold": [0.50, 0.74],
    "Method": ["Default threshold", "Selected using training OOF F1"],
    "Precision": [0.1379, 0.2133],
    "Recall": [0.8000, 0.6400],
    "F1": [0.2353, 0.3200],
})
FEATURES = pd.DataFrame({
    "Feature": ["age", "work_type_Children", "work_type_Self-Employed", "smoking_status_Never Smoked", "work_type_Govt_Job", "ever_married_Yes", "Residence_type_Rural", "work_type_Private", "gender_Male", "avg_glucose_level", "hypertension", "smoking_status_Smokes", "smoking_status_Unknown", "gender_Female", "Residence_type_Urban"],
    "Coefficient": [1.8799, 0.6825, -0.4713, -0.3252, -0.2548, -0.2387, -0.2343, -0.2306, -0.2195, 0.1991, 0.1765, 0.1688, -0.1565, -0.0890, -0.0837],
})

st.title("🫀 Healthcare Stroke Prediction")
st.caption("Interactive results dashboard · Based on the uploaded Group 3 project notebook")
st.info("The model-performance figures shown here are the recorded results from your notebook. Upload the raw or cleaned CSV to activate dataset-specific EDA charts. No patient dataset is bundled with this app.")

with st.sidebar:
    st.header("Dataset")
    uploaded = st.file_uploader("Upload healthcare stroke CSV", type=["csv"])
    st.caption("Expected target column: `stroke` (0 = No, 1 = Yes).")
    st.divider()
    st.markdown("**Notebook evaluation setup**")
    st.write("80/20 stratified train-test split")
    st.write("5-fold stratified cross-validation")
    st.write("Models: Logistic Regression, Decision Tree, Random Forest")
    st.write("Selected threshold: 0.74")

if uploaded is not None:
    try:
        data = pd.read_csv(uploaded, encoding="utf-8-sig")
        data.columns = data.columns.str.strip()
        st.success(f"Dataset loaded: {len(data):,} rows × {len(data.columns)} columns")
    except Exception as exc:
        st.error(f"Could not read this CSV: {exc}")
        data = None
else:
    data = None

# Summary metrics from notebook
m1, m2, m3, m4 = st.columns(4)
m1.metric("Original records", "5,110")
m2.metric("Stroke cases", "249", "4.87% of records")
m3.metric("Best test ROC-AUC", "0.8437", "Logistic Regression")
m4.metric("Best test F1", "0.3200", "Threshold 0.74")

tabs = st.tabs(["Overview", "Dataset EDA", "Model comparison", "SMOTENC & CV", "Threshold & features", "Data preview"])

with tabs[0]:
    st.subheader("Project workflow")
    steps = ["Dataset cleaning", "Exploratory data analysis", "Feature encoding & scaling", "Stratified 80/20 split", "Model training", "Evaluation", "Threshold tuning & feature drivers"]
    cols = st.columns(4)
    for i, step in enumerate(steps):
        cols[i % 4].success(f"{i+1}. {step}")
    st.subheader("Key findings from the notebook")
    st.markdown("""
    - Logistic Regression achieved the strongest **stroke recall** in the test evaluation (0.80) and the highest ROC-AUC (0.8437).
    - Random Forest had the highest accuracy (0.9491) but detected **0.00** of the positive stroke cases at the notebook's default threshold. Accuracy alone is therefore misleading for this imbalanced dataset.
    - The notebook's training-only out-of-fold threshold selection chose **0.74**; test F1 increased from 0.2353 to 0.3200 while recall changed from 0.80 to 0.64.
    - SMOTENC increased Random Forest recall from 0.00 to 0.20, but reduced Logistic Regression F1 from 0.2353 to 0.2175.
    """)
    st.warning("Educational project only. This dashboard is not a medical diagnostic tool and must not be used to make healthcare decisions.")

with tabs[1]:
    st.subheader("Explore your uploaded dataset")
    if data is None:
        st.warning("Upload your CSV in the left sidebar to display live dataset charts here.")
    else:
        a, b, c = st.columns(3)
        a.metric("Rows", f"{len(data):,}")
        b.metric("Columns", len(data.columns))
        c.metric("Duplicate rows", f"{int(data.duplicated().sum()):,}")
        st.markdown("**Missing values by column**")
        missing = data.isna().sum().rename_axis("Feature").reset_index(name="Missing values")
        missing = missing[missing["Missing values"] > 0].sort_values("Missing values", ascending=False)
        if missing.empty:
            st.success("No missing values found in the uploaded file.")
        else:
            st.plotly_chart(px.bar(missing, x="Feature", y="Missing values", title="Missing values by feature"), use_container_width=True)
        if "stroke" in data.columns:
            counts = data["stroke"].value_counts(dropna=False).sort_index().rename_axis("stroke").reset_index(name="Patients")
            counts["Class"] = counts["stroke"].map({0: "No stroke (0)", 1: "Stroke (1)"}).fillna(counts["stroke"].astype(str))
            st.plotly_chart(px.bar(counts, x="Class", y="Patients", color="Class", title="Stroke / non-stroke distribution", text="Patients"), use_container_width=True)
            st.caption("Class imbalance matters: the notebook reports 4,861 non-stroke and 249 stroke records.")
        numeric = data.select_dtypes(include=np.number).columns.tolist()
        useful = [x for x in ["age", "bmi", "avg_glucose_level"] if x in numeric]
        if useful:
            chosen = st.multiselect("Numeric distributions", numeric, default=useful)
            if chosen:
                long_df = data[chosen].melt(var_name="Feature", value_name="Value").dropna()
                st.plotly_chart(px.histogram(long_df, x="Value", facet_col="Feature", facet_col_wrap=2, title="Numeric feature distributions", marginal="box"), use_container_width=True)
        categorical = [x for x in ["gender", "hypertension", "heart_disease", "ever_married", "work_type", "Residence_type", "smoking_status"] if x in data.columns]
        if "stroke" in data.columns and categorical:
            feature = st.selectbox("Compare stroke counts by", categorical)
            chart_df = data.groupby([feature, "stroke"], dropna=False).size().reset_index(name="Patients")
            chart_df["Stroke class"] = chart_df["stroke"].map({0: "No stroke", 1: "Stroke"}).fillna(chart_df["stroke"].astype(str))
            st.plotly_chart(px.bar(chart_df, x=feature, y="Patients", color="Stroke class", barmode="group", title=f"Stroke distribution by {feature}"), use_container_width=True)
        if len(numeric) > 1:
            st.plotly_chart(px.imshow(data[numeric].corr(), text_auto=".2f", aspect="auto", title="Numeric feature correlation heatmap", color_continuous_scale="RdBu_r", zmin=-1, zmax=1), use_container_width=True)

with tabs[2]:
    st.subheader("Test-set model performance")
    st.dataframe(TEST_RESULTS.style.format({c: "{:.4f}" for c in TEST_RESULTS.columns if c != "Model"}), use_container_width=True, hide_index=True)
    metric = st.selectbox("Metric to visualize", ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"], key="test_metric")
    st.plotly_chart(px.bar(TEST_RESULTS, x="Model", y=metric, color="Model", range_y=[0, 1], title=f"Test-set {metric} comparison", text_auto=".3f"), use_container_width=True)
    st.subheader("Five-fold cross-validation")
    st.dataframe(CV_RESULTS.style.format({c: "{:.4f}" for c in CV_RESULTS.columns if c != "Model"}), use_container_width=True, hide_index=True)
    st.plotly_chart(px.bar(CV_RESULTS.melt("Model", var_name="Metric", value_name="Score"), x="Model", y="Score", color="Metric", barmode="group", range_y=[0, 1], title="Five-fold cross-validation metrics"), use_container_width=True)

with tabs[3]:
    st.subheader("Baseline vs SMOTENC (training data only)")
    st.dataframe(SMOTE_RESULTS, use_container_width=True, hide_index=True)
    metric = st.radio("SMOTENC comparison metric", ["F1", "Recall"], horizontal=True)
    st.plotly_chart(px.bar(SMOTE_RESULTS, x="Model", y=metric, color="Method", barmode="group", range_y=[0, 1], title=f"Baseline vs SMOTENC: {metric}"), use_container_width=True)
    st.subheader("Mean results across ten train-test splits")
    st.dataframe(SPLIT_RESULTS, use_container_width=True, hide_index=True)
    st.plotly_chart(px.bar(SPLIT_RESULTS.melt("Model", var_name="Metric", value_name="Score"), x="Model", y="Score", color="Metric", barmode="group", range_y=[0, 1], title="Ten-split mean F1 and recall"), use_container_width=True)
    st.caption("The notebook reports 3,690 synthetic training rows added by SMOTENC; the test set remained unchanged at 1,022 rows.")

with tabs[4]:
    st.subheader("Decision threshold comparison")
    st.dataframe(THRESHOLD_RESULTS, use_container_width=True, hide_index=True)
    st.plotly_chart(px.bar(THRESHOLD_RESULTS.melt(id_vars=["Threshold", "Method"], value_vars=["Precision", "Recall", "F1"], var_name="Metric", value_name="Score"), x="Metric", y="Score", color="Method", barmode="group", range_y=[0, 1], title="Threshold 0.50 vs 0.74"), use_container_width=True)
    st.subheader("Top logistic-regression coefficients")
    view = FEATURES.sort_values("Coefficient")
    st.plotly_chart(px.bar(view, x="Coefficient", y="Feature", orientation="h", color="Coefficient", color_continuous_scale="RdBu", title="Feature coefficients (signed)"), use_container_width=True)
    st.caption("Coefficients are model weights, not proof of causation or clinical importance. Positive values increase the model's log-odds; negative values decrease them, relative to the encoded reference categories.")

with tabs[5]:
    if data is None:
        st.info("Upload a CSV to inspect its rows and columns.")
    else:
        st.subheader("Uploaded data preview")
        st.write("Column types")
        st.dataframe(pd.DataFrame({"Column": data.columns, "Data type": data.dtypes.astype(str).values, "Missing": data.isna().sum().values}), use_container_width=True, hide_index=True)
        st.dataframe(data.head(100), use_container_width=True)
        st.download_button("Download uploaded data as CSV", data.to_csv(index=False).encode("utf-8"), "uploaded_stroke_data.csv", "text/csv")

st.divider()
st.caption("Group 3 · Healthcare Stroke Prediction | Dashboard displays notebook-recorded model metrics and live charts from your uploaded CSV.")
