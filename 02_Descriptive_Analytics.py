import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from utils import (
    load_and_clean, inject_light_theme_css, style_fig, OUTCOME_COLOR_MAP,
    NUMERIC_COLS, ALL_EMIRATES
)

st.set_page_config(page_title="Descriptive Analytics", page_icon="📈", layout="wide")
inject_light_theme_css()

st.title("Descriptive Analytics")
st.caption("Career outcome is cross-tabulated against process and demographic variables, not "
           "income alone, and the leakage relationship uncovered during cleaning is surfaced "
           "here as a genuine descriptive insight.")

df, _ = load_and_clean()

# ---- Slicers -----------------------------------------------------------
st.sidebar.header("Filters")
emirate_sel = st.sidebar.multiselect("Emirate", ALL_EMIRATES, default=ALL_EMIRATES)
nat_sel = st.sidebar.multiselect(
    "Nationality Region", sorted(df["Nationality Region"].unique()),
    default=sorted(df["Nationality Region"].unique())
)
stage_sel = st.sidebar.multiselect(
    "Career Stage", sorted(df["Career Stage"].unique()),
    default=sorted(df["Career Stage"].unique())
)

fdf = df[
    df["Emirate"].isin(emirate_sel) &
    df["Nationality Region"].isin(nat_sel) &
    df["Career Stage"].isin(stage_sel)
]

st.info(f"Showing {len(fdf):,} of {len(df):,} mentees based on the current filters.")

st.markdown(
    """
    <div class="callout">
    <b>Leakage finding.</b> Career Outcome is almost perfectly separated by two fields:
    average Income Growth Percent is about -1.5 among Limited outcomes versus about +20.9 among
    Positive outcomes, and average Goals Completed is about 1.4 versus 3.1. Because these two
    fields essentially encode the label itself, they are excluded from every predictive feature
    set used later in this dashboard. Income Growth Percent is instead used as its own regression
    target in Tab 5, since it is the more granular version of the same underlying signal.
    </div>
    """,
    unsafe_allow_html=True,
)

lc1, lc2 = st.columns(2)
with lc1:
    fig = px.box(
        fdf, x="Career Outcome", y="Income Growth Percent", color="Career Outcome",
        color_discrete_map=OUTCOME_COLOR_MAP,
        title="Income Growth Percent by Career Outcome (Leakage Check)"
    )
    st.plotly_chart(style_fig(fig, height=360), use_container_width=True)
with lc2:
    fig = px.box(
        fdf, x="Career Outcome", y="Goals Completed", color="Career Outcome",
        color_discrete_map=OUTCOME_COLOR_MAP,
        title="Goals Completed by Career Outcome (Leakage Check)"
    )
    st.plotly_chart(style_fig(fig, height=360), use_container_width=True)

st.markdown("---")
st.subheader("Career Outcome Cross-Tabulations")

crosstab_dims = [
    "Career Stage", "Goal Type", "Primary Challenge", "Education Level",
    "Target Industry", "Mentor Industry Match", "Subscription Tier", "Employment Status"
]
dim_choice = st.selectbox("Cross-tabulate Career Outcome against", crosstab_dims)

ct = pd.crosstab(fdf[dim_choice], fdf["Career Outcome"], normalize="index") * 100
ct = ct.reset_index().melt(id_vars=dim_choice, var_name="Career Outcome", value_name="Percent")
fig = px.bar(
    ct, x=dim_choice, y="Percent", color="Career Outcome", barmode="stack",
    color_discrete_map=OUTCOME_COLOR_MAP,
    title=f"Career Outcome Distribution by {dim_choice}"
)
fig.update_xaxes(tickangle=-30)
st.plotly_chart(style_fig(fig, height=450), use_container_width=True)

st.markdown("---")
st.subheader("Correlation Heatmap Across Numeric Features")
corr = fdf[NUMERIC_COLS].corr().round(2)
fig = px.imshow(
    corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto",
    title="Numeric Feature Correlation Matrix"
)
st.plotly_chart(style_fig(fig, height=650, legend_bottom=False), use_container_width=True)
st.caption(
    "Notice Income Growth Percent and Goals Completed correlate strongly with each other and "
    "with Confidence Score, another reason to treat them as co-outcomes of mentee success rather "
    "than independent predictors."
)

st.markdown("---")
st.subheader("Distribution Explorer")
num_choice = st.selectbox("Numeric feature", NUMERIC_COLS, index=NUMERIC_COLS.index("Age"))
fig = px.histogram(
    fdf, x=num_choice, color="Career Outcome", barmode="overlay", opacity=0.65,
    color_discrete_map=OUTCOME_COLOR_MAP,
    marginal="box",
    title=f"Distribution of {num_choice} by Career Outcome"
)
st.plotly_chart(style_fig(fig, height=420), use_container_width=True)
