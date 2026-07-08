import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve
)

from utils import load_and_clean, inject_light_theme_css, style_fig, OUTCOME_COLOR_MAP, PALETTE

st.set_page_config(page_title="Classification: Career Outcome", page_icon="🎯", layout="wide")
inject_light_theme_css()

st.title("Classification: Career Outcome")
st.caption("Target: Career Outcome (Positive vs Limited). Income Growth Percent and Goals "
           "Completed are excluded from the feature set because they define the label itself.")

df, _ = load_and_clean()

NUM_FEATURES = [
    "Age", "Years Experience", "Sessions Attended", "Messages Sent", "Number Of Mentors",
    "Mentor Match Score", "Average Session Rating", "Response Time Hours", "Skills Gained",
    "Months Active", "Confidence Score",
]
CAT_FEATURES = [
    "Education Level", "Career Stage", "Employment Status", "Goal Type",
    "Primary Challenge", "Mentor Industry Match",
]

st.markdown(
    """
    <div class="callout">
    <b>Confidence Score is included but flagged.</b> It correlates with Income Growth Percent at
    r = 0.79, which makes it plausible that mentees report higher confidence only after they have
    already progressed, i.e. a co-outcome rather than a true leading indicator. Rather than
    silently including or excluding it, this page trains every model twice: once with Confidence
    Score in the feature set and once without, so you can see exactly how much of each model's
    performance depends on it.
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("Feature set used in this tab"):
    st.write("Numeric:", ", ".join(NUM_FEATURES))
    st.write("Categorical:", ", ".join(CAT_FEATURES))
    st.write("Excluded for leakage: Income Growth Percent, Goals Completed")

y = (df["Career Outcome"] == "Positive").astype(int)
class_counts = y.value_counts()
st.info(f"Class balance: {class_counts[1]} Positive vs {class_counts[0]} Limited "
        f"({class_counts[1]/len(y):.0%} Positive). Stratified train/test split preserves this ratio.")


@st.cache_resource(show_spinner=True)
def train_all_models(include_confidence: bool):
    num_feats = NUM_FEATURES if include_confidence else [f for f in NUM_FEATURES if f != "Confidence Score"]
    X = df[num_feats + CAT_FEATURES]
    yy = (df["Career Outcome"] == "Positive").astype(int)

    pre = ColumnTransformer([
        ("num", StandardScaler(), num_feats),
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
        cv = cross_validate(
            pipe, X, yy, cv=StratifiedKFold(5, shuffle=True, random_state=42),
            scoring=["accuracy", "precision", "recall", "f1", "roc_auc"]
        )
        fpr, tpr, _ = roc_curve(yte, proba)
        results[name] = dict(
            pipe=pipe, yte=yte, pred=pred, proba=proba,
            accuracy=accuracy_score(yte, pred),
            precision=precision_score(yte, pred),
            recall=recall_score(yte, pred),
            f1=f1_score(yte, pred),
            roc_auc=roc_auc_score(yte, proba),
            cv_accuracy=cv["test_accuracy"].mean(),
            cv_f1=cv["test_f1"].mean(),
            cv_roc_auc=cv["test_roc_auc"].mean(),
            fpr=fpr, tpr=tpr,
            num_feats=num_feats,
        )
    return results


with st.spinner("Training KNN, Decision Tree, Random Forest, and Gradient Boosting..."):
    results_with_conf = train_all_models(True)
    results_no_conf = train_all_models(False)

st.markdown("---")
st.subheader("Model Comparison")

metric_rows = []
for name, r in results_with_conf.items():
    metric_rows.append({
        "Model": name, "Accuracy": r["accuracy"], "Precision": r["precision"],
        "Recall": r["recall"], "F1 Score": r["f1"], "ROC AUC": r["roc_auc"],
        "5-Fold CV Accuracy": r["cv_accuracy"],
    })
metrics_df = pd.DataFrame(metric_rows).set_index("Model").round(3)
st.dataframe(metrics_df.style.highlight_max(axis=0, color="#DCEEE6"), use_container_width=True)
st.caption("A model that always predicted Positive would score roughly "
           f"{y.mean():.0%} accuracy trivially, so precision, recall, F1 and ROC AUC are reported "
           "alongside accuracy rather than accuracy alone.")

model_choice = st.selectbox("Inspect a model in detail", list(results_with_conf.keys()), index=2)
r = results_with_conf[model_choice]

c1, c2 = st.columns(2)
with c1:
    cm = confusion_matrix(r["yte"], r["pred"])
    fig = px.imshow(
        cm, text_auto=True, color_continuous_scale="Blues",
        x=["Predicted Limited", "Predicted Positive"], y=["Actual Limited", "Actual Positive"],
        title=f"{model_choice}: Confusion Matrix"
    )
    st.plotly_chart(style_fig(fig, height=380, legend_bottom=False), use_container_width=True)

with c2:
    fig = go.Figure()
    for name, rr in results_with_conf.items():
        fig.add_trace(go.Scatter(x=rr["fpr"], y=rr["tpr"], mode="lines", name=f"{name} (AUC {rr['roc_auc']:.2f})"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="Random"))
    fig.update_layout(title="ROC Curves, All Models", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    st.plotly_chart(style_fig(fig, height=380), use_container_width=True)

st.markdown("---")
st.subheader("Feature Importance")
imp_model_choice = st.radio("Show importance for", ["Random Forest", "Gradient Boosting"], horizontal=True)
rr = results_with_conf[imp_model_choice]
pipe = rr["pipe"]
ohe = pipe.named_steps["pre"].named_transformers_["cat"]
feature_names = rr["num_feats"] + list(ohe.get_feature_names_out(CAT_FEATURES))
importances = pipe.named_steps["clf"].feature_importances_
imp_df = pd.DataFrame({"Feature": feature_names, "Importance": importances}).sort_values("Importance", ascending=False).head(15)
fig = px.bar(
    imp_df.sort_values("Importance"), x="Importance", y="Feature", orientation="h",
    color="Importance", color_continuous_scale="Blues",
    title=f"Top 15 Feature Importances, {imp_model_choice}"
)
st.plotly_chart(style_fig(fig, height=500, legend_bottom=False), use_container_width=True)
st.caption("This connects back to the diagnostic tab: Mentor Match Score and Sessions Attended "
           "typically rank near the top, confirming mentor fit and engagement effort both carry "
           "real predictive weight, alongside process variables like Response Time Hours.")

st.markdown("---")
st.subheader("Confidence Score Sensitivity Analysis")
st.write(
    "Comparing the same four models trained with and without Confidence Score in the feature "
    "set isolates how much of their performance leans on a field that may itself be a "
    "co-outcome of mentee success."
)

sens_rows = []
for name in results_with_conf:
    sens_rows.append({
        "Model": name,
        "ROC AUC With Confidence Score": results_with_conf[name]["roc_auc"],
        "ROC AUC Without Confidence Score": results_no_conf[name]["roc_auc"],
        "F1 With Confidence Score": results_with_conf[name]["f1"],
        "F1 Without Confidence Score": results_no_conf[name]["f1"],
    })
sens_df = pd.DataFrame(sens_rows)
sens_melt = sens_df.melt(id_vars="Model",
                          value_vars=["ROC AUC With Confidence Score", "ROC AUC Without Confidence Score"],
                          var_name="Feature Set", value_name="ROC AUC")
fig = px.bar(
    sens_melt, x="Model", y="ROC AUC", color="Feature Set", barmode="group",
    color_discrete_sequence=[PALETTE["primary"], PALETTE["accent"]],
    title="ROC AUC With vs Without Confidence Score"
)
fig.update_yaxes(range=[0.5, 1.0])
st.plotly_chart(style_fig(fig, height=420), use_container_width=True)

avg_drop = (sens_df["ROC AUC With Confidence Score"] - sens_df["ROC AUC Without Confidence Score"]).mean()
st.markdown(
    f"""
    <div class="finding-box">
    Removing Confidence Score changes average ROC AUC across the four models by
    {avg_drop:+.3f}. {"This is a meaningful drop, meaning Confidence Score is doing real predictive "
    "work and its ambiguous causal direction should be kept in mind when acting on this model."
    if avg_drop > 0.02 else
    "This is a small change, meaning the models rely mainly on Sessions Attended, Mentor Match "
    "Score, and other process variables rather than on Confidence Score, which is reassuring "
    "given its ambiguous causal direction."}
    </div>
    """,
    unsafe_allow_html=True,
)
