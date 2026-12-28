from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="ChurnIQ", page_icon="📊", layout="wide")

INK, MUTED, LINE = "#ECE8DF", "#98A3B8", "#25304A"
BG, SURFACE, GOLD = "#0A0F1C", "#121A2C", "#C9A96A"
TEAL, CORAL, AMBER, BLUE = "#4DB6A5", "#E27D6B", "#C9A96A", "#7E9FD6"
STATUS_COLORS = {"Retained": BLUE, "Churned": GOLD}
BASE = Path(__file__).parent

st.html(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700&family=Newsreader:opsz,wght@6..72,500&display=swap');
:root {{color-scheme:dark;}}
.stApp, [data-testid="stAppViewContainer"] {{color:{INK};
  background:radial-gradient(1100px 500px at 75% -10%,#17233F 0,transparent 70%),{BG};}}
[data-testid="stHeader"] {{background:transparent;}}
.block-container {{max-width:1320px; padding-top:3.2rem;}}
html, body, p, label, input, button, li {{font-family:'Manrope',sans-serif;}}
h1,h2,h3 {{font-family:'Newsreader',Georgia,serif !important; font-weight:500 !important; color:{INK} !important;}}
.stApp p, .stApp li, .stApp label {{color:{INK};}}
[data-testid="stCaptionContainer"] {{opacity:1;}}
[data-testid="stCaptionContainer"] p {{color:{MUTED};}}

.head {{position:relative; border-bottom:1px solid {LINE}; padding-bottom:22px; margin-bottom:14px;}}
.head::after {{content:""; position:absolute; left:0; bottom:-1px; width:72px; height:2px; background:{GOLD};}}
.head h1 {{font-size:42px; letter-spacing:-.01em; margin:0; padding:0;}}
.stApp .head p {{color:{MUTED}; margin:8px 0 0; font-size:15px;}}

.kpi, [class*="st-key-card"] {{border:1px solid {LINE}; border-radius:14px;
  background:linear-gradient(160deg,#16203A 0,{SURFACE} 55%,#0F1626 100%);
  box-shadow:inset 0 1px 0 rgba(255,255,255,.04), 0 14px 32px -18px rgba(0,0,0,.8);}}
.kpi {{position:relative; overflow:hidden; padding:20px 20px 18px; min-height:112px;}}
.kpi::before {{content:""; position:absolute; top:0; left:20px; width:36px; height:2px; background:var(--a);}}
.kpi span {{color:{MUTED}; font-size:13px; font-weight:500;}}
.kpi b {{display:block; margin-top:6px; font:500 36px 'Newsreader',Georgia,serif; color:{INK}; font-variant-numeric:lining-nums tabular-nums;}}
[class*="st-key-card"] {{padding:14px;}}

[data-testid="stSidebar"] {{background:#070B15; border-right:1px solid {LINE};}}
[data-testid="stSidebar"] h2 {{color:{GOLD} !important; font-size:30px;}}
[data-testid="stSidebar"] hr {{border-color:{LINE};}}
[data-testid="stSidebar"] [role="radiogroup"] {{gap:6px;}}
[data-testid="stSidebar"] [role="radiogroup"] label {{width:100%; padding:10px 14px; border-radius:8px; border:1px solid transparent;}}
[data-testid="stSidebar"] [role="radiogroup"] label p {{color:{INK}; font-size:15px; font-weight:600;}}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{background:{SURFACE};}}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{background:linear-gradient(90deg,rgba(201,169,106,.18),rgba(201,169,106,.03));
  border-color:rgba(201,169,106,.35); box-shadow:inset 3px 0 0 {GOLD};}}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:focus-visible) {{outline:2px solid {GOLD};}}

[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"], [data-testid="stNumberInput"] input,
[data-testid="stNumberInput"] button {{background:#0D1424 !important; color:{INK} !important; border-color:{LINE} !important;}}
[data-baseweb="select"] *, [data-baseweb="select"] svg {{color:{INK}; fill:{INK};}}
[data-baseweb="popover"] ul, [data-baseweb="popover"] li, [data-testid="stSelectboxVirtualDropdown"] {{background:{SURFACE} !important; color:{INK} !important;}}
[data-baseweb="popover"] li:hover {{background:#222D48 !important;}}
.stButton button, .stDownloadButton button {{background:transparent; color:{INK}; border:1px solid rgba(201,169,106,.55); border-radius:8px; font-weight:600;}}
.stButton button:hover, .stDownloadButton button:hover {{background:{GOLD}; border-color:{GOLD}; color:{BG};}}
.stButton button:hover p, .stDownloadButton button:hover p {{color:{BG};}}
[data-baseweb="tab-list"] {{border-bottom:1px solid {LINE}; gap:22px;}}
[data-baseweb="tab-highlight"] {{background:{GOLD} !important;}}
[data-baseweb="tab"][aria-selected="true"] p {{color:{GOLD};}}
[data-testid="stAlert"] > div {{background:{SURFACE}; border:1px solid {LINE}; border-left:3px solid {GOLD}; border-radius:10px;}}
[data-testid="stAlert"] p {{color:{INK};}}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {{font-family:'Newsreader',Georgia,serif; color:{INK};}}

[data-testid="stSelectbox"] [role="group"], [data-testid="stNumberInputContainer"] {{background:#0D1424 !important; border-color:{LINE} !important;}}
[data-testid="stSelectbox"] input, [data-testid="stSelectbox"] button {{color:{INK} !important; -webkit-text-fill-color:{INK};}}
[role="listbox"] {{background:{SURFACE} !important;}}
[role="option"], [role="option"] * {{color:{INK} !important;}}
[role="option"]:hover, [role="option"][data-focused] {{background:#222D48 !important;}}

.scale {{position:relative; height:8px; border-radius:4px; margin:30px 0 40px;
  background:linear-gradient(90deg,rgba(77,182,165,.45) 0 var(--t),rgba(226,125,107,.45) var(--t) 100%);}}
.scale i {{position:absolute; top:-7px; width:4px; height:22px; margin-left:-2px; border-radius:2px; background:{GOLD};
  box-shadow:0 0 12px {GOLD}; left:var(--p);}}
.scale small {{position:absolute; top:18px; left:var(--t); transform:translateX(-50%); white-space:nowrap; color:{MUTED};}}
</style>""")




@st.cache_data
def load_data():
    import os
    import kagglehub

    # Pass the Streamlit secret to KaggleHub securely
    os.environ["KAGGLE_API_TOKEN"] = st.secrets["KAGGLE_API_TOKEN"]

    csv_path = kagglehub.dataset_download(
        "blastchar/telco-customer-churn",
        path="WA_Fn-UseC_-Telco-Customer-Churn.csv"
    )

    data = pd.read_csv(csv_path)

    data["TotalCharges_clean"] = pd.to_numeric(
        data["TotalCharges"], errors="coerce"
    ).fillna(0)

    data["Status"] = data["Churn"].map({
        "Yes": "Churned",
        "No": "Retained"
    })

    data["Tenure group"] = pd.cut(
        data["tenure"],
        [-1, 12, 24, 48, 60, 72],
        labels=["0–12", "13–24", "25–48", "49–60", "61–72"]
    )

    return data




@st.cache_resource
def load_model():
    model_path = BASE / "models/customer_churn_gb_pipeline.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    artifact = joblib.load(model_path)
    if "model" not in artifact or "threshold" not in artifact:
        raise ValueError("Model artifact must contain 'model' and 'threshold'.")
    return artifact["model"], float(artifact["threshold"])


df = load_data()
model, threshold = load_model()
FEATURES = list(model.feature_names_in_)


@st.cache_data
def test_predictions(_data, _model):
    """Rebuild the notebook's test split (same seed and stratification)."""
    _, X_test, _, y_test = train_test_split(
        _data[FEATURES], _data["Churn"], test_size=0.2, random_state=42, stratify=_data["Churn"])
    return (y_test == "Yes").astype(int).to_numpy(), _model.predict_proba(X_test)[:, 1]


def header(title, subtitle):
    st.html(f'<div class="head"><h1>{title}</h1><p>{subtitle}</p></div>')


def kpis(items):
    for col, (label, value, accent) in zip(st.columns(len(items)), items):
        col.html(f'<div class="kpi" style="--a:{accent}"><span>{label}</span><b>{value}</b></div>')


def show(fig, title, height=330):
    fig.update_layout(
        title=dict(text=title, font=dict(family="Newsreader, Georgia, serif", size=20, color=INK), x=0.02), height=height,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Manrope, sans-serif", color=MUTED, size=13),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=GOLD, font=dict(color=INK)),
        margin=dict(l=16, r=16, t=60, b=16),
        legend=dict(title="", orientation="h", y=1.12, x=1, xanchor="right"))
    fig.update_xaxes(showgrid=False, linecolor=LINE, automargin=True)
    fig.update_yaxes(gridcolor=LINE, zeroline=False, automargin=True)
    with st.container(border=True, key=f"card_{title}"):
        st.plotly_chart(fig, theme=None, config={"displayModeBar": False})


def rates(data, column):
    out = data.groupby(column, observed=True)["Churn"].agg(
        rate=lambda s: s.eq("Yes").mean() * 100, customers="size")
    return out.reset_index()


def comparison(data, column, title, metric):
    if metric == "Churn rate":
        fig = px.bar(rates(data, column), x=column, y="rate", text_auto=".1f",
                     hover_data=["customers"], color_discrete_sequence=[BLUE],
                     labels={"rate": "Churn rate (%)", column: ""})
    else:
        counts = data.groupby([column, "Status"], observed=True).size().reset_index(name="Customers")
        fig = px.bar(counts, x=column, y="Customers", color="Status", barmode="group",
                     color_discrete_map=STATUS_COLORS, labels={column: ""})
    show(fig, title)


def donut(data, title):
    counts = data["Status"].value_counts().reset_index()
    fig = px.pie(counts, names="Status", values="count", hole=0.68, color="Status",
                 color_discrete_map=STATUS_COLORS)
    fig.update_traces(textinfo="percent", marker=dict(line=dict(color=SURFACE, width=3)))
    fig.add_annotation(text=f"{len(data):,}<br>customers", showarrow=False,
                       font=dict(size=18, color=INK))
    show(fig, title)


# Sidebar
st.sidebar.markdown("## :material/monitoring: ChurnIQ")
st.sidebar.caption("Customer churn analytics")
page = st.sidebar.radio("Navigate", ["Business Overview", "Churn Analysis",
                                     "Churn Prediction", "Model Performance"],
                        label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.caption(f"Model: Gradient Boosting  \nThreshold: {threshold:.2f}  \nData: IBM Telco")

if page == "Business Overview":
    header("Customer Churn Intelligence", "Understand the overall customer base and churn patterns.")
    lost = df["Churn"].eq("Yes")
    kpis([("Total customers", f"{len(df):,}", BLUE),
          ("Churned customers", f"{lost.sum():,}", CORAL),
          ("Retained customers", f"{(~lost).sum():,}", TEAL),
          ("Churn rate", f"{lost.mean():.2%}", AMBER)])
    left, right = st.columns([2, 3])
    with left:
        donut(df, "Retained and churned")
    with right:
        comparison(df, "Contract", "Churn rate by contract", "Churn rate")
    left, right = st.columns(2)
    with left:
        comparison(df, "Tenure group", "Churn rate by tenure (months)", "Churn rate")
    with right:
        comparison(df, "InternetService", "Churn rate by internet service", "Churn rate")
    monthly_lost = df.loc[lost, "MonthlyCharges"].sum()
    st.info(f"Churned customers accounted for **{monthly_lost:,.0f}** in monthly charges, "
            f"{monthly_lost / df['MonthlyCharges'].sum():.1%} of the total.")

elif page == "Churn Analysis":
    header("Explore Churn Patterns", "Investigate customer segments and identify churn trends.")
    with st.container(border=True, key="card_filters"):
        a, b, c = st.columns([2, 3, 2])
        contract = a.selectbox("Contract", ["All", "Month-to-month", "One year", "Two year"])
        low, high = b.slider("Tenure (months)", 0, 72, (0, 72))
        metric = c.radio("Compare by", ["Churn rate", "Customer count"], horizontal=True)

    by_tenure = df[df["tenure"].between(low, high)]
    data = by_tenure if contract == "All" else by_tenure[by_tenure["Contract"] == contract]

    if data.empty:
        st.warning("No customers match these filters. Widen the tenure range or choose All contracts.")
    else:
        rate = data["Churn"].eq("Yes").mean() * 100
        gap = rate - df["Churn"].eq("Yes").mean() * 100
        kpis([("Customers in segment", f"{len(data):,}", BLUE),
              ("Churn rate", f"{rate:.2f}%", CORAL),
              ("Retained customers", f"{data['Churn'].eq('No').sum():,}", TEAL),
              ("Difference from overall", f"{gap:+.1f} pts", AMBER)])
        left, right = st.columns([2, 3])
        with left:
            donut(data, "Selected segment")
        with right:
            comparison(by_tenure, "Contract", "All contracts in this tenure range", metric)
        left, right = st.columns(2)
        with left:
            comparison(data, "PaymentMethod", "Payment method", metric)
        with right:
            comparison(data, "InternetService", "Internet service", metric)
        comparison(data, "Tenure group", "Tenure (months)", metric)

        st.subheader("What this segment shows")
        for column, name in [("Contract", "contract"), ("PaymentMethod", "payment method"),
                             ("Tenure group", "tenure band (months)")]:
            table = rates(data, column)
            if len(table) > 1:
                top = table.loc[table["rate"].idxmax()]
                st.markdown(f"- Highest churn by {name}: **{top[column]}**, {top['rate']:.1f}% "
                            f"of {int(top['customers']):,} customers.")
        if len(data) < 50:
            st.caption("This segment has fewer than 50 customers, so treat its rates with caution.")
        st.download_button("Download this segment as CSV",
                           data.drop(columns=["Status", "Tenure group"]).to_csv(index=False),
                           "churn_segment.csv", "text/csv")

elif page == "Churn Prediction":
    header("Predict Customer Churn", "Estimate the likelihood of an individual customer leaving.")

    ADDONS = {"OnlineSecurity": "Online security", "OnlineBackup": "Online backup",
              "DeviceProtection": "Device protection", "TechSupport": "Tech support",
              "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies"}
    typical = dict(gender="Female", SeniorCitizen=0, Partner="No", Dependents="No", tenure=12,
                   PhoneService="Yes", MultipleLines="No", InternetService="DSL",
                   Contract="Month-to-month", PaperlessBilling="Yes",
                   PaymentMethod="Electronic check", MonthlyCharges=70.0,
                   TotalCharges_clean=840.0, **{k: "No" for k in ADDONS})
    presets = {
        "Higher-risk example": {**typical, "tenure": 2, "InternetService": "Fiber optic",
                                "MonthlyCharges": 90.0, "TotalCharges_clean": 180.0},
        "Lower-risk example": {**typical, "tenure": 60, "Partner": "Yes", "Contract": "Two year",
                               "PaymentMethod": "Credit card (automatic)", "PaperlessBilling": "No",
                               "OnlineSecurity": "Yes", "TechSupport": "Yes",
                               "MonthlyCharges": 65.0, "TotalCharges_clean": 3900.0},
    }
    for key, value in typical.items():
        # "saved_inputs" restores the form after the user visits another page.
        st.session_state.setdefault(key, st.session_state.get("saved_inputs", {}).get(key, value))

    for col, (name, values) in zip(st.columns([1, 1, 3]), presets.items()):
        col.button(name, on_click=st.session_state.update, args=(values,), width="stretch")

    inputs, result = st.columns([3, 2], gap="large")

    def pick(box, label, key, options, **kwargs):
        if st.session_state.get(key) not in options:
            st.session_state[key] = options[0]
        return box.selectbox(label, options, key=key, **kwargs)

    row = {}
    yes_no = ["No", "Yes"]
    with inputs:
        personal, services, account = st.tabs(["Personal", "Services", "Contract and billing"])
        with personal:
            a, b = st.columns(2)
            row["gender"] = pick(a, "Gender", "gender", ["Female", "Male"])
            row["SeniorCitizen"] = pick(b, "Senior citizen", "SeniorCitizen", [0, 1],
                                        format_func=lambda v: "Yes" if v else "No")
            row["Partner"] = pick(a, "Has a partner", "Partner", yes_no)
            row["Dependents"] = pick(b, "Has dependents", "Dependents", yes_no)
        with services:
            a, b = st.columns(2)
            row["PhoneService"] = pick(a, "Phone service", "PhoneService", yes_no)
            phone = row["PhoneService"] == "Yes"
            row["MultipleLines"] = pick(b, "Multiple lines", "MultipleLines",
                                        yes_no if phone else ["No phone service"], disabled=not phone)
            row["InternetService"] = pick(a, "Internet service", "InternetService",
                                          ["DSL", "Fiber optic", "No"])
            online = row["InternetService"] != "No"
            for i, (key, label) in enumerate(ADDONS.items()):
                row[key] = pick(b if i % 2 == 0 else a, label, key,
                                yes_no if online else ["No internet service"], disabled=not online)
        with account:
            a, b = st.columns(2)
            row["Contract"] = pick(a, "Contract", "Contract",
                                   ["Month-to-month", "One year", "Two year"])
            row["PaymentMethod"] = pick(b, "Payment method", "PaymentMethod", [
                "Electronic check", "Mailed check", "Bank transfer (automatic)",
                "Credit card (automatic)"])
            row["PaperlessBilling"] = pick(a, "Paperless billing", "PaperlessBilling", yes_no)
            row["tenure"] = b.number_input("Tenure (months)", 0, 72, key="tenure")
            row["MonthlyCharges"] = a.number_input("Monthly charges", 0.0, step=1.0,
                                                   key="MonthlyCharges")
            row["TotalCharges_clean"] = b.number_input("Total charges", 0.0, step=10.0,
                                                       key="TotalCharges_clean")

    st.session_state["saved_inputs"] = row.copy()
    customer = pd.DataFrame([row])[FEATURES]
    probability = float(model.predict_proba(customer)[0, 1])
    churns = probability >= threshold

    with result, st.container(border=True, key="card_result"):
        st.caption("Churn probability")
        st.html(f"""<div style="font:500 68px 'Newsreader',Georgia,serif;
            color:{CORAL if churns else TEAL}">{probability:.2%}</div>
            <div class="scale" style="--t:{threshold:.0%};--p:{probability:.2%}">
            <i></i><small>Threshold {threshold:.0%}</small></div>""")
        if churns:
            st.error("**Likely to churn.** Above the classification threshold.")
        else:
            st.success("**Likely to stay.** Below the classification threshold.")

        # One-change-at-a-time sensitivity check
        changes = {}
        if row["Contract"] != "Two year":
            changes["Two-year contract"] = {"Contract": "Two year"}
        if not row["PaymentMethod"].endswith("(automatic)"):
            changes["Automatic card payment"] = {"PaymentMethod": "Credit card (automatic)"}
        for key in ("TechSupport", "OnlineSecurity"):
            if row[key] == "No":
                changes[f"Add {ADDONS[key].lower()}"] = {key: "Yes"}
        if changes:
            st.markdown("**If one thing were different**")
            for label, change in changes.items():
                new = float(model.predict_proba(customer.assign(**change))[0, 1])
                st.markdown(f"{label}: {new:.1%} ({(new - probability) * 100:+.1f} pts)")
            st.caption("Each scenario changes one input while keeping the other inputs fixed. "
                       "These are model-based what-if comparisons, not causal estimates or "
                       "guaranteed outcomes.")

else:
    header("Model Evaluation", "Review the predictive performance of the Gradient Boosting model.")
    y_true, scores = test_predictions(df, model)
    predicted = scores >= threshold
    auc = roc_auc_score(y_true, scores)
    kpis([("Accuracy", f"{accuracy_score(y_true, predicted):.2%}", BLUE),
          ("Precision", f"{precision_score(y_true, predicted):.2%}", AMBER),
          ("Recall", f"{recall_score(y_true, predicted):.2%}", CORAL),
          ("F1-score", f"{f1_score(y_true, predicted):.2%}", TEAL),
          ("ROC-AUC", f"{auc:.4f}", INK)])
    st.caption(f"Gradient Boosting Classifier, threshold {threshold:.2f}, "
               f"{len(y_true):,} test customers.")

    left, right = st.columns(2)
    with left:
        matrix = confusion_matrix(y_true, predicted)
        fig = px.imshow(matrix, x=["Stay", "Churn"], y=["Stayed", "Churned"], text_auto=True,
                        color_continuous_scale=["#18233C", "#4A6FB0"],
                        labels=dict(x="Predicted", y="Actual", color="Customers"), aspect="auto")
        fig.update_layout(coloraxis_showscale=False)
        show(fig, "Confusion matrix", 380)
    with right:
        fpr, tpr, _ = roc_curve(y_true, scores)
        fig = go.Figure([
            go.Scatter(x=fpr, y=tpr, line=dict(color=GOLD, width=3), name="Model"),
            go.Scatter(x=[0, 1], y=[0, 1], line=dict(color="#56627C", dash="dash"), name="Random")])
        fig.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate")
        show(fig, f"ROC curve (AUC {auc:.3f})", 380)

    left, right = st.columns(2)
    with left:
        names = model[:-1].get_feature_names_out()
        weights = pd.Series(model[-1].feature_importances_, index=names)
        grouped_importance = {}
        for feature in FEATURES:
            matching = [n for n in names if n.split("__", 1)[-1] == feature
                        or n.split("__", 1)[-1].startswith(feature + "_")]
            if not matching:
                st.warning(f"Could not find transformed columns for: {feature}")
                continue
            grouped_importance[feature.replace("_clean", "")] = weights[matching].sum()
        grouped = pd.Series(grouped_importance).nlargest(8).sort_values()
        fig = px.bar(x=grouped.values, y=grouped.index, orientation="h",
                     color_discrete_sequence=[BLUE], labels={"x": "Importance", "y": ""})
        fig.update_yaxes(ticksuffix="   ")
        show(fig, "Most influential features", 380)
    with right, st.container(border=True, key="card_threshold"):
        st.markdown("**Threshold trade-off**")
        trial = st.slider("Try a threshold", 0.10, 0.90, threshold, 0.05)
        flagged = scores >= trial
        a, b, c = st.columns(3)
        a.metric("Precision", f"{precision_score(y_true, flagged, zero_division=0):.1%}")
        b.metric("Recall", f"{recall_score(y_true, flagged):.1%}")
        c.metric("Flagged", f"{flagged.sum():,}")
        st.caption(f"For illustration only. The deployed threshold stays at {threshold:.2f}; "
                   "it should not be re-chosen from test results.")

    st.warning("**Evaluation caveat.** The test set was used more than once while comparing models "
               "and settings, so these figures may be somewhat optimistic for new customers. "
               "The 0.35 threshold was chosen from out-of-fold training predictions.")
