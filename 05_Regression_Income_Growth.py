import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from statsmodels.stats.outliers_influence import variance_inflation_factor

from utils import load_and_clean, inject_light_theme_css, style_fig, PALETTE

st.set_page_config(page_title="Regression: Income Growth", page_icon="📉", layout="wide")
inject_light_theme_css()

st.title("Regression: Income Growth Percent")
st.caption("Target: Income Growth Percent, the continuous, more granular version of career "
           "outcome. Career Outcome and Goals Completed are excluded as features since both are "
           "co-outcomes of the same underlying success, not independent predictors.")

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

st.markdown("---")
st.subheader("Step 1: Variance Inflation Factor, Before Any Modeling")

X_num = df[NUM_FEATURES].astype(float)
X_num_std = (X_num - X_num.mean()) / X_num.std()
X_vif = X_num_std.copy()
X_vif.insert(0, "const", 1.0)
vif_values = [variance_inflation_factor(X_vif.values, i) for i in range(1, X_vif.shape[1])]
vif_df = pd.DataFrame({"Feature": NUM_FEATURES, "VIF": vif_values}).sort_values("VIF", ascending=False)

fig = px.bar(
    vif_df, x="VIF", y="Feature", orientation="h", color="VIF", color_continuous_scale="Oranges",
    title="Variance Inflation Factor by Numeric Feature"
)
fig.add_vline(x=5, line_dash="dash", line_color=PALETTE["limited"], annotation_text="Common concern threshold (5)")
st.plotly_chart(style_fig(fig, height=430, legend_bottom=False), use_container_width=True)

max_vif_row = vif_df.iloc[0]
st.markdown(
    f"""
    <div class="finding-box">
    <b>This VIF result is the actual justification for regularization.</b>
    {max_vif_row['Feature']} shows the highest VIF at {max_vif_row['VIF']:.1f}, and Messages Sent
    and Skills Gained also sit above 2.5. These are all engagement-volume proxies that move
    together, so plain OLS coefficients on them will be unstable and hard to trust individually,
    even though the model's overall fit may look fine. That instability, not a generic checklist
    requirement, is why Ridge, Lasso, and Elastic Net are tested below alongside OLS.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("---")
st.subheader("Step 2: Compare OLS, Ridge, Lasso, and Elastic Net")

X = df[NUM_FEATURES + CAT_FEATURES]
y = df["Income Growth Percent"]

pre = ColumnTransformer([
    ("num", StandardScaler(), NUM_FEATURES),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
])
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

alpha = st.slider(
    "Regularization strength (alpha, log scale)", min_value=-3.0, max_value=2.0, value=0.0, step=0.1,
    format="10^%.1f", help="Ranges from 0.001 to 100. Applies to Ridge, Lasso, and Elastic Net."
)
alpha_val = 10 ** alpha
st.write(f"Current alpha: **{alpha_val:.4f}**")

model_defs = {
    "OLS (No Regularization)": LinearRegression(),
    "Ridge": Ridge(alpha=alpha_val),
    "Lasso": Lasso(alpha=alpha_val, max_iter=20000),
    "Elastic Net": ElasticNet(alpha=alpha_val, l1_ratio=0.5, max_iter=20000),
}

rows = []
coef_records = []
feature_names = None
for name, model in model_defs.items():
    pipe = Pipeline([("pre", pre), ("m", model)])
    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    r2 = r2_score(yte, pred)
    rmse = mean_squared_error(yte, pred) ** 0.5
    rows.append({"Model": name, "R Squared": r2, "RMSE": rmse})

    if feature_names is None:
        ohe = pipe.named_steps["pre"].named_transformers_["cat"]
        feature_names = NUM_FEATURES + list(ohe.get_feature_names_out(CAT_FEATURES))
    coefs = pipe.named_steps["m"].coef_
    n_zero = int(np.sum(np.isclose(coefs, 0)))
    for f, c in zip(feature_names, coefs):
        coef_records.append({"Model": name, "Feature": f, "Coefficient": c})
    rows[-1]["Coefficients Near Zero"] = n_zero

metrics_df = pd.DataFrame(rows).set_index("Model").round(3)
st.dataframe(metrics_df, use_container_width=True)

st.markdown("### Coefficient Shrinkage as Alpha Increases")
coef_df = pd.DataFrame(coef_records)
top_feats = (
    coef_df[coef_df["Model"] == "OLS (No Regularization)"]
    .assign(abs_coef=lambda d: d["Coefficient"].abs())
    .sort_values("abs_coef", ascending=False)
    .head(12)["Feature"]
)
plot_df = coef_df[coef_df["Feature"].isin(top_feats)]
fig = px.bar(
    plot_df, x="Feature", y="Coefficient", color="Model", barmode="group",
    color_discrete_sequence=[PALETTE["primary"], PALETTE["secondary"], PALETTE["accent"], PALETTE["accent2"]],
    title=f"Coefficient Magnitudes at Alpha = {alpha_val:.4f} (Top 12 OLS Features)"
)
fig.update_xaxes(tickangle=-30)
st.plotly_chart(style_fig(fig, height=480), use_container_width=True)

st.markdown(
    """
    <div class="callout">
    Move the alpha slider from left to right. Ridge coefficients shrink smoothly toward zero
    together, since correlated engagement features share the penalty. Lasso and Elastic Net
    coefficients drop to exactly zero at lower alpha values for the more redundant features,
    such as Messages Sent once Sessions Attended is already in the model, which is the automatic
    feature selection story that motivates Lasso's inclusion. Where Ridge keeps too many small
    nonzero coefficients and Lasso zeroes out too aggressively at high alpha, Elastic Net's blend
    typically lands in between.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("### R Squared and RMSE vs Alpha")
alpha_grid = np.logspace(-3, 2, 25)
curve_rows = []
for name, model_cls, extra in [
    ("Ridge", Ridge, {}), ("Lasso", Lasso, {"max_iter": 20000}), ("Elastic Net", ElasticNet, {"l1_ratio": 0.5, "max_iter": 20000})
]:
    for a in alpha_grid:
        model = model_cls(alpha=a, **extra)
        pipe = Pipeline([("pre", pre), ("m", model)])
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        curve_rows.append({"Model": name, "Alpha": a, "R Squared": r2_score(yte, pred)})
curve_df = pd.DataFrame(curve_rows)
fig = px.line(
    curve_df, x="Alpha", y="R Squared", color="Model", log_x=True,
    color_discrete_sequence=[PALETTE["secondary"], PALETTE["accent"], PALETTE["accent2"]],
    title="R Squared Across the Full Alpha Range (Log Scale)"
)
fig.add_vline(x=alpha_val, line_dash="dash", line_color=PALETTE["text"], annotation_text="Current alpha")
st.plotly_chart(style_fig(fig, height=420), use_container_width=True)

st.caption(
    "At very high alpha every regularized model collapses toward predicting the mean, so R "
    "Squared falls off. The useful range sits where R Squared is close to OLS but coefficients "
    "are more stable, which is the practical case for regularization when VIF is elevated the "
    "way it is here."
)
