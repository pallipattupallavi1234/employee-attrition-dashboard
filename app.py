"""
Employee Attrition Prediction and HR Analytics Dashboard
Run:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "hr_attrition.csv"
MODEL_PATH = ROOT / "models" / "attrition_model.joblib"
META_PATH = ROOT / "models" / "metadata.json"

st.set_page_config(page_title="HR Attrition Dashboard", page_icon="📊", layout="wide")


# ----------------------------------------------------------------------------
# Loading helpers
# ----------------------------------------------------------------------------
@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["AttritionFlag"] = (df["Attrition"].astype(str).str.lower() == "yes").astype(int)
    return df


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_meta() -> dict:
    return json.loads(META_PATH.read_text())


def risk_level(p: float):
    if p >= 0.60:
        return "High", "#d62728"
    if p >= 0.30:
        return "Medium", "#ff7f0e"
    return "Low", "#2ca02c"


def rate_by(df: pd.DataFrame, col: str) -> pd.DataFrame:
    out = df.groupby(col)["AttritionFlag"].agg(["mean", "sum", "count"]).reset_index()
    out["Attrition Rate (%)"] = (out["mean"] * 100).round(1)
    return out.rename(columns={"sum": "Leavers", "count": "Employees"}).drop(columns="mean")


def recommendations(row: dict, df: pd.DataFrame) -> list:
    tips = []
    if row["OverTime"] == "Yes":
        tips.append("Reduce overtime or rebalance workload - overtime is one of the strongest attrition drivers.")
    if row["JobSatisfaction"] <= 2:
        tips.append("Hold a one-to-one career conversation and review role fit (low job satisfaction).")
    if row["EnvironmentSatisfaction"] <= 2:
        tips.append("Look into team / workplace environment issues (low environment satisfaction).")
    if row["WorkLifeBalance"] <= 2:
        tips.append("Offer flexible hours or hybrid work to improve work-life balance.")
    if row["YearsSinceLastPromotion"] >= 4:
        tips.append("Review the promotion path - a long time since the last promotion.")
    level_median = df.loc[df["JobLevel"] == row["JobLevel"], "MonthlyIncome"].median()
    if row["MonthlyIncome"] < level_median * 0.9:
        tips.append("Run a compensation review - salary is below the median for this job level.")
    if row["DistanceFromHome"] >= 20:
        tips.append("Consider remote days or a transport allowance (long commute).")
    if row["BusinessTravel"] == "Travel_Frequently":
        tips.append("Reduce frequent travel or provide travel compensation.")
    if row["StockOptionLevel"] == 0:
        tips.append("Consider stock options / long-term incentives for retention.")
    if row["NumCompaniesWorked"] >= 5 and row["YearsAtCompany"] < 3:
        tips.append("Assign a mentor and strengthen onboarding (history of frequent job changes).")
    if not tips:
        tips.append("No major risk drivers found - continue regular check-ins.")
    return tips


# ----------------------------------------------------------------------------
# Guard: make sure data + model exist
# ----------------------------------------------------------------------------
if not (DATA_PATH.exists() and MODEL_PATH.exists() and META_PATH.exists()):
    st.error("Dataset or trained model not found.")
    st.code("python src/generate_data.py\npython src/train_model.py", language="bash")
    st.stop()

df_all = load_data()
model = load_model()
meta = load_meta()

# ----------------------------------------------------------------------------
# Sidebar navigation
# ----------------------------------------------------------------------------
st.sidebar.title("📊 HR Attrition")
page = st.sidebar.radio(
    "Go to",
    ["Dashboard", "Predict Attrition", "Batch Prediction", "Model Performance", "Data Explorer"],
)
st.sidebar.caption(f"Model: {meta['best_model']}  |  Records: {meta['n_rows']}")

# ============================================================================
# PAGE 1 - Dashboard
# ============================================================================
if page == "Dashboard":
    st.title("HR Analytics Dashboard")

    with st.sidebar.expander("Filters", expanded=True):
        depts = st.multiselect("Department", sorted(df_all["Department"].unique()),
                               default=sorted(df_all["Department"].unique()))
        genders = st.multiselect("Gender", sorted(df_all["Gender"].unique()),
                                 default=sorted(df_all["Gender"].unique()))
        age_min, age_max = int(df_all["Age"].min()), int(df_all["Age"].max())
        age_range = st.slider("Age range", age_min, age_max, (age_min, age_max))

    df = df_all[df_all["Department"].isin(depts) & df_all["Gender"].isin(genders)
                & df_all["Age"].between(*age_range)]
    if df.empty:
        st.warning("No employees match the selected filters.")
        st.stop()

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Employees", f"{len(df):,}")
    k2.metric("Employees Left", f"{int(df['AttritionFlag'].sum()):,}")
    k3.metric("Attrition Rate", f"{df['AttritionFlag'].mean() * 100:.1f}%")
    k4.metric("Avg Monthly Income", f"{df['MonthlyIncome'].mean():,.0f}")
    k5.metric("Avg Tenure (yrs)", f"{df['YearsAtCompany'].mean():.1f}")

    # Auto-generated insights
    dept_rate = rate_by(df, "Department").sort_values("Attrition Rate (%)", ascending=False).iloc[0]
    ot = rate_by(df, "OverTime").set_index("OverTime")["Attrition Rate (%)"]
    insights = [f"Highest attrition department: **{dept_rate['Department']}** ({dept_rate['Attrition Rate (%)']}%)."]
    if {"Yes", "No"} <= set(ot.index):
        insights.append(f"Employees working overtime leave at **{ot['Yes']}%** vs **{ot['No']}%** for those who don't.")
    st.info("\n\n".join(insights))

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(rate_by(df, "Department"), x="Department", y="Attrition Rate (%)",
                     text="Attrition Rate (%)", title="Attrition Rate by Department")
        st.plotly_chart(fig)
    with c2:
        fig = px.bar(rate_by(df, "OverTime"), x="OverTime", y="Attrition Rate (%)",
                     text="Attrition Rate (%)", title="Attrition Rate by Overtime")
        st.plotly_chart(fig)

    c3, c4 = st.columns(2)
    with c3:
        fig = px.histogram(df, x="Age", color="Attrition", nbins=20, barmode="overlay",
                           opacity=0.7, title="Age Distribution by Attrition")
        st.plotly_chart(fig)
    with c4:
        jr = rate_by(df, "JobRole").sort_values("Attrition Rate (%)")
        fig = px.bar(jr, x="Attrition Rate (%)", y="JobRole", orientation="h",
                     text="Attrition Rate (%)", title="Attrition Rate by Job Role")
        st.plotly_chart(fig)

    c5, c6 = st.columns(2)
    with c5:
        fig = px.box(df, x="Attrition", y="MonthlyIncome", color="Attrition",
                     title="Monthly Income vs Attrition")
        st.plotly_chart(fig)
    with c6:
        fig = px.bar(rate_by(df, "JobSatisfaction"), x="JobSatisfaction", y="Attrition Rate (%)",
                     text="Attrition Rate (%)", title="Attrition Rate by Job Satisfaction (1=Low, 4=High)")
        st.plotly_chart(fig)

    c7, c8 = st.columns(2)
    with c7:
        tmp = df.copy()
        tmp["Tenure Band"] = pd.cut(tmp["YearsAtCompany"], [-1, 2, 5, 10, 20, 100],
                                    labels=["0-2", "3-5", "6-10", "11-20", "20+"])
        tb = tmp.groupby("Tenure Band", observed=True)["AttritionFlag"].mean().mul(100).round(1).reset_index()
        tb.columns = ["Tenure Band", "Attrition Rate (%)"]
        fig = px.bar(tb, x="Tenure Band", y="Attrition Rate (%)", text="Attrition Rate (%)",
                     title="Attrition Rate by Years at Company")
        st.plotly_chart(fig)
    with c8:
        corr = (df.select_dtypes("number").corr()["AttritionFlag"]
                .drop("AttritionFlag").dropna().sort_values())
        corr = corr.tail(8).combine_first(corr.head(8)).sort_values()
        fig = px.bar(x=corr.values, y=corr.index, orientation="h",
                     labels={"x": "Correlation with attrition", "y": ""},
                     title="Top Correlated Numeric Features")
        st.plotly_chart(fig)

# ============================================================================
# PAGE 2 - Predict one employee
# ============================================================================
elif page == "Predict Attrition":
    st.title("Predict Employee Attrition")
    st.caption("Fill in the employee details. Fields not shown use typical (median / most common) values.")

    with st.form("predict_form"):
        a, b, c = st.columns(3)
        with a:
            age = st.number_input("Age", 18, 65, 32)
            department = st.selectbox("Department", sorted(df_all["Department"].unique()))
            job_role = st.selectbox("Job Role", sorted(df_all["JobRole"].unique()))
            job_level = st.slider("Job Level", 1, 5, 2)
            marital = st.selectbox("Marital Status", sorted(df_all["MaritalStatus"].unique()))
            total_years = st.number_input("Total Working Years", 0, 45, 8)
        with b:
            income = st.number_input("Monthly Income", 1000, 30000, 5000, step=100)
            overtime = st.selectbox("OverTime", ["No", "Yes"])
            travel = st.selectbox("Business Travel", sorted(df_all["BusinessTravel"].unique()))
            distance = st.slider("Distance From Home (km)", 1, 30, 8)
            stock = st.slider("Stock Option Level", 0, 3, 0)
            num_comp = st.slider("Companies Worked Before", 0, 9, 2)
        with c:
            job_sat = st.slider("Job Satisfaction (1-4)", 1, 4, 3)
            env_sat = st.slider("Environment Satisfaction (1-4)", 1, 4, 3)
            wlb = st.slider("Work-Life Balance (1-4)", 1, 4, 3)
            job_inv = st.slider("Job Involvement (1-4)", 1, 4, 3)
            yrs_company = st.number_input("Years at Company", 0, 40, 3)
            yrs_promo = st.number_input("Years Since Last Promotion", 0, 20, 1)
        submitted = st.form_submit_button("Predict")

    if submitted:
        row = dict(meta["defaults"])
        row.update({
            "Age": age, "Department": department, "JobRole": job_role, "JobLevel": job_level,
            "MaritalStatus": marital, "TotalWorkingYears": total_years, "MonthlyIncome": income,
            "OverTime": overtime, "BusinessTravel": travel, "DistanceFromHome": distance,
            "StockOptionLevel": stock, "NumCompaniesWorked": num_comp,
            "JobSatisfaction": job_sat, "EnvironmentSatisfaction": env_sat,
            "WorkLifeBalance": wlb, "JobInvolvement": job_inv,
            "YearsAtCompany": yrs_company, "YearsSinceLastPromotion": yrs_promo,
            "YearsInCurrentRole": min(yrs_company, meta["defaults"]["YearsInCurrentRole"]),
            "YearsWithCurrManager": min(yrs_company, meta["defaults"]["YearsWithCurrManager"]),
        })
        X = pd.DataFrame([row])[meta["features"]]
        prob = float(model.predict_proba(X)[0, 1])
        level, color = risk_level(prob)

        left, right = st.columns([1, 1])
        with left:
            gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=prob * 100, number={"suffix": "%"},
                title={"text": f"Attrition Probability - {level} Risk"},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
                       "steps": [{"range": [0, 30], "color": "#e6f4ea"},
                                 {"range": [30, 60], "color": "#fff4e0"},
                                 {"range": [60, 100], "color": "#fde8e8"}]}))
            st.plotly_chart(gauge)
        with right:
            st.subheader("Suggested retention actions")
            for tip in recommendations(row, df_all):
                st.write(f"- {tip}")

# ============================================================================
# PAGE 3 - Batch prediction
# ============================================================================
elif page == "Batch Prediction":
    st.title("Batch Prediction (CSV upload)")
    st.caption("Upload a CSV with the same columns as the training data (the Attrition column is optional).")
    sample = df_all.drop(columns=["AttritionFlag", "Attrition"]).head(20)
    st.download_button("Download sample CSV template", sample.to_csv(index=False),
                       file_name="sample_employees.csv", mime="text/csv")

    up = st.file_uploader("Upload employee CSV", type="csv")
    if up is not None:
        new = pd.read_csv(up)
        missing = [c for c in meta["features"] if c not in new.columns]
        if missing:
            st.error(f"Missing required columns: {', '.join(missing)}")
        else:
            probs = model.predict_proba(new[meta["features"]])[:, 1]
            out = new.copy()
            out["AttritionProbability"] = (probs * 100).round(1)
            out["RiskLevel"] = [risk_level(p)[0] for p in probs]
            m1, m2, m3 = st.columns(3)
            m1.metric("Employees scored", len(out))
            m2.metric("High risk", int((out["RiskLevel"] == "High").sum()))
            m3.metric("Medium risk", int((out["RiskLevel"] == "Medium").sum()))
            st.dataframe(out.sort_values("AttritionProbability", ascending=False))
            st.download_button("Download predictions", out.to_csv(index=False),
                               file_name="attrition_predictions.csv", mime="text/csv")

# ============================================================================
# PAGE 4 - Model performance
# ============================================================================
elif page == "Model Performance":
    st.title("Model Performance")
    st.write(f"Selected model: **{meta['best_model']}** (best F1 on the 20% hold-out test set)")

    mt = pd.DataFrame(meta["metrics"]).T.round(3)
    mt.index.name = "Model"
    st.subheader("Model comparison")
    st.dataframe(mt)

    c1, c2 = st.columns(2)
    with c1:
        cm = meta["confusion_matrix"]
        fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                        x=["Predicted Stay", "Predicted Leave"], y=["Actual Stay", "Actual Leave"],
                        title="Confusion Matrix")
        st.plotly_chart(fig)
    with c2:
        roc = meta["roc"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", name="ROC curve"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random",
                                 line={"dash": "dash"}))
        fig.update_layout(title=f"ROC Curve (AUC = {meta['metrics'][meta['best_model']]['roc_auc']:.3f})",
                          xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        st.plotly_chart(fig)

    imp = pd.DataFrame(meta["importance"]).sort_values("importance")
    fig = px.bar(imp, x="importance", y="feature", orientation="h",
                 title="Feature Importance (permutation, drop in ROC-AUC)")
    st.plotly_chart(fig)

# ============================================================================
# PAGE 5 - Data explorer
# ============================================================================
else:
    st.title("Data Explorer")
    show = df_all.drop(columns=["AttritionFlag"])
    status = st.selectbox("Attrition status", ["All", "Yes", "No"])
    if status != "All":
        show = show[show["Attrition"] == status]
    st.write(f"{len(show):,} records")
    st.dataframe(show)
    st.download_button("Download filtered data", show.to_csv(index=False),
                       file_name="hr_data_filtered.csv", mime="text/csv")
