# ayesha-iqbal-shahab-aslam-group-3
Ml Project
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Results Visualizer", layout="wide")
st.title("My Machine Learning Project")
st.write("Upload your results CSV to inspect metrics, charts, errors, and exports.")

st.sidebar.header("Results File")
uploaded = st.sidebar.file_uploader("Upload results CSV", type=["csv"])

if uploaded is None:
    st.info("No CSV uploaded yet — showing sample results so you can preview the layout.")
    rng = np.random.default_rng(42)
    actual = rng.integers(0, 2, size=120)
    prob = np.clip(actual * 0.72 + rng.normal(0.14, 0.18, size=120), 0, 1)
    pred = (prob >= 0.5).astype(int)
    df = pd.DataFrame(
        {
            "id": np.arange(1, 121),
            "actual": actual,
            "prediction": pred,
            "confidence": np.round(prob, 3),
        }
    )
else:
    df = pd.read_csv(uploaded)

if df.empty:
    st.warning("The uploaded CSV is empty.")
    st.stop()

# Column mapping
cols = list(df.columns)
with st.sidebar.expander("Map Columns", expanded=True):
    pred_col = st.selectbox("Prediction column", cols, index=cols.index("prediction") if "prediction" in cols else 0)
    actual_options = ["(None)"] + cols
    default_actual = cols.index("actual") + 1 if "actual" in cols else 0
    actual_col = st.selectbox("Actual / Ground-truth column", actual_options, index=default_actual)

has_actual = actual_col != "(None)"
y_pred = df[pred_col]
y_true = df[actual_col] if has_actual else None

# Task detection: classification vs regression
is_classification = False
if has_actual:
    both_discrete = (
        (pd.api.types.is_object_dtype(y_true) or pd.api.types.is_bool_dtype(y_true) or y_true.nunique() <= 15)
        and (pd.api.types.is_object_dtype(y_pred) or pd.api.types.is_bool_dtype(y_pred) or y_pred.nunique() <= 15)
    )
    is_classification = both_discrete

# KPI metrics
st.subheader("Summary Metrics")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", f"{len(df):,}")

if has_actual and is_classification:
    acc = (y_true.astype(str) == y_pred.astype(str)).mean()
    mismatches = int((y_true.astype(str) != y_pred.astype(str)).sum())
    c2.metric("Accuracy", f"{acc:.2%}")
    c3.metric("Errors", f"{mismatches:,}")
    c4.metric("Classes", f"{y_true.nunique()}")
elif has_actual:
    err = pd.to_numeric(y_pred, errors="coerce") - pd.to_numeric(y_true, errors="coerce")
    mae = err.abs().mean()
    rmse = np.sqrt((err**2).mean())
    c2.metric("MAE", f"{mae:.4f}")
    c3.metric("RMSE", f"{rmse:.4f}")
    c4.metric("Mean Error", f"{err.mean():+.4f}")
else:
    if pd.api.types.is_numeric_dtype(y_pred):
        c2.metric("Mean Pred", f"{y_pred.mean():.4f}")
        c3.metric("Min / Max", f"{y_pred.min():.2f} / {y_pred.max():.2f}")
    else:
        c2.metric("Top Class", str(y_pred.mode().iloc[0]))
        c3.metric("Unique Preds", f"{y_pred.nunique()}")
    c4.metric("Ground Truth", "Not provided")

# Visualizations
st.subheader("Visualizations")
tab_dist, tab_eval, tab_table = st.tabs(["Distribution", "Actual vs. Prediction", "Results Table"])

with tab_dist:
    counts = df[pred_col].value_counts().sort_index()
    if pd.api.types.is_numeric_dtype(y_pred) and y_pred.nunique() > 15:
        hist, edges = np.histogram(pd.to_numeric(y_pred, errors="coerce").dropna(), bins=20)
        labels = [f"{edges[i]:.2f}–{edges[i+1]:.2f}" for i in range(len(hist))]
        st.bar_chart(pd.DataFrame({"count": hist}, index=labels))
    else:
        st.bar_chart(counts)

with tab_eval:
    if not has_actual:
        st.info("Select an Actual / Ground-truth column in the sidebar to compare results.")
    elif is_classification:
        cm = pd.crosstab(y_true.rename("actual"), y_pred.rename("prediction"))
        st.caption("Confusion Matrix (rows = actual, columns = prediction)")
        st.dataframe(cm, use_container_width=True)

        # Per-class counts comparison
        comp = pd.DataFrame(
            {
                "actual": y_true.value_counts(),
                "prediction": y_pred.value_counts(),
            }
        ).fillna(0)
        st.bar_chart(comp)
    else:
        num_df = pd.DataFrame(
            {
                "actual": pd.to_numeric(y_true, errors="coerce"),
                "prediction": pd.to_numeric(y_pred, errors="coerce"),
            }
        ).dropna()
        num_df["error"] = num_df["prediction"] - num_df["actual"]
        st.line_chart(num_df[["actual", "prediction"]].head(200))
        st.caption("Error (prediction - actual) over rows")
        st.bar_chart(num_df["error"].head(200))

with tab_table:
    view_df = df.copy()
    if has_actual:
        if is_classification:
            view_df["is_error"] = y_true.astype(str) != y_pred.astype(str)
        else:
            view_df["abs_error"] = (
                pd.to_numeric(y_pred, errors="coerce") - pd.to_numeric(y_true, errors="coerce")
            ).abs()

    only_errors = st.checkbox("Show errors only", value=False) if has_actual else False
    if only_errors and is_classification:
        view_df = view_df[view_df["is_error"]]
    elif only_errors and not is_classification:
        view_df = view_df.sort_values("abs_error", ascending=False)

    st.dataframe(view_df, use_container_width=True, height=380)
    st.download_button(
        "Download filtered results CSV",
        data=view_df.to_csv(index=False).encode("utf-8"),
        file_name="filtered_results.csv",
        mime="text/csv",
    )
    
