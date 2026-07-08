import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
)

from utils import load_and_clean, inject_light_theme_css, style_fig, PLAN_COLOR_MAP, PALETTE, PLAN, CONVERTED

st.set_page_config(page_title="Classification: Subscription Conversion", page_icon="💳", layout="wide")
inject_light_theme_css()

st.title("Classification: Subscription Conversion")
st.caption("Target: Converted, meaning Paid (Basic or Premium collapsed into a single Paid tier) "
           "versus Free. This is a separate business question from career outcome and does not "
           "reuse the Tab 4 model.")

df, _ = load_and_clean()

NUM_FEATURES = ["Mentor Match Score", "Sessions Attended", "Messages Sent",
                 "Average Session Rating", "Response Time Hours"]
CAT_FEATURES = ["Signup Channel", "Referred Friend", "Primary Challenge",
                 "Goal Type", "Target Industry", "Career Stage"]

st.markdown(
    """
    <div class="callout">
    Churned and Days To Subscribe are excluded from this feature set on purpose. Both fields only
    exist after a user has already converted to a paid tier, so using them to predict conversion
    would be circular, the same category of problem as the Income Growth leakage in Tab 4.
    </div>
    """,
    unsafe_allow_html=True,
)

y = df[CONVERTED]
plan_counts = df[PLAN].value_counts()
st.info(f"Class balance: {plan_counts.get('Paid',0)} Paid vs {plan_counts.get('Free',0)} Free "
        f"({plan_counts.get('Paid',0)/len(df):.0%} Paid).")


@st.cache_resource(show_spinner=True)
def train_conversion_models():
    X = df[NUM_FEATURES + CAT_FEATURES]
    yy = df[CONVERTED]
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
    ])
    Xtr, Xte, ytr, yte = train_test_split(X, yy, test_size=0.2, stratify=yy, random_state=42)
    model_defs = {
        "KNN": KNeighborsClassifier(n_neighbors=15),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }
    results = {}
    for name, clf in model_defs.items():
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        proba = pipe.predict_proba(Xte)[:, 1]
        cv = cross_validate(pipe, X, yy, cv=StratifiedKFold(5, shuffle=True, random_state=42),
                             scoring=["accuracy", "f1", "roc_auc"])
        results[name] = dict(
            pipe=pipe, yte=yte, pred=pred, proba=proba,
            accuracy=accuracy_score(yte, pred), precision=precision_score(yte, pred),
            recall=recall_score(yte, pred), f1=f1_score(yte, pred),
            roc_auc=roc_auc_score(yte, proba), cv_accuracy=cv["test_accuracy"].mean(),
        )
    return results


with st.spinner("Training conversion models..."):
    results = train_conversion_models()

metrics_df = pd.DataFrame([
    {"Model": n, "Accuracy": r["accuracy"], "Precision": r["precision"], "Recall": r["recall"],
     "F1 Score": r["f1"], "ROC AUC": r["roc_auc"], "5-Fold CV Accuracy": r["cv_accuracy"]}
    for n, r in results.items()
]).set_index("Model").round(3)
st.subheader("Model Comparison")
st.dataframe(metrics_df.style.highlight_max(axis=0, color="#DCEEE6"), use_container_width=True)

model_choice = st.selectbox("Inspect a model", list(results.keys()), index=2, key="conv_model_select")
r = results[model_choice]

c1, c2 = st.columns(2)
with c1:
    cm = confusion_matrix(r["yte"], r["pred"])
    fig = px.imshow(
        cm, text_auto=True, color_continuous_scale="Purples",
        x=["Predicted Free", "Predicted Paid"], y=["Actual Free", "Actual Paid"],
        title=f"{model_choice}: Confusion Matrix"
    )
    st.plotly_chart(style_fig(fig, height=380, legend_bottom=False), use_container_width=True)

with c2:
    if hasattr(r["pipe"].named_steps["clf"], "feature_importances_"):
        ohe = r["pipe"].named_steps["pre"].named_transformers_["cat"]
        feature_names = NUM_FEATURES + list(ohe.get_feature_names_out(CAT_FEATURES))
        importances = r["pipe"].named_steps["clf"].feature_importances_
        imp_df = pd.DataFrame({"Feature": feature_names, "Importance": importances}).sort_values(
            "Importance", ascending=False).head(10)
        fig = px.bar(
            imp_df.sort_values("Importance"), x="Importance", y="Feature", orientation="h",
            color="Importance", color_continuous_scale="Purples",
            title=f"Top 10 Feature Importances, {model_choice}"
        )
        st.plotly_chart(style_fig(fig, height=380, legend_bottom=False), use_container_width=True)
    else:
        st.info("Feature importance is only available for Decision Tree, Random Forest, and "
                "Gradient Boosting. Select one of those models above to see it.")

st.markdown("---")
st.subheader("Where This Model Agrees With the Career Outcome Model")
st.markdown(
    """
    <div class="finding-box">
    Signup Channel and Referred Friend are conversion-specific signals with no obvious link to
    career outcome, which is expected since they describe how someone found MentorMatch rather
    than how their mentorship unfolds. Mentor Match Score, however, tends to appear as an
    important driver in both this model and the Tab 4 career outcome model. That overlap is a
    genuine finding worth acting on: a strong mentor match plausibly drives both platform revenue
    and mentee value at the same time, rather than trading one off against the other.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("### Conversion Rate by Signup Channel and Referral")
c3, c4 = st.columns(2)
with c3:
    ch = df.groupby("Signup Channel")[CONVERTED].mean().mul(100).reset_index().sort_values(CONVERTED, ascending=False)
    fig = px.bar(ch, x="Signup Channel", y=CONVERTED, color="Signup Channel",
                 color_discrete_sequence=px.colors.qualitative.Prism,
                 title="Paid Conversion Rate by Signup Channel", labels={CONVERTED: "Percent Paid"})
    fig.update_layout(showlegend=False)
    fig.update_xaxes(tickangle=-20)
    st.plotly_chart(style_fig(fig, height=380), use_container_width=True)
with c4:
    rf = df.groupby("Referred Friend")[CONVERTED].mean().mul(100).reset_index()
    fig = px.bar(rf, x="Referred Friend", y=CONVERTED, color="Referred Friend",
                 color_discrete_sequence=[PALETTE["neutral"], PALETTE["primary"]],
                 title="Paid Conversion Rate by Referral Status", labels={CONVERTED: "Percent Paid"})
    fig.update_layout(showlegend=False)
    st.plotly_chart(style_fig(fig, height=380), use_container_width=True)
