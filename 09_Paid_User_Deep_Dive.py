import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from scipy import stats

from utils import load_and_clean, get_paid_only, inject_light_theme_css, style_fig, \
    OUTCOME_COLOR_MAP, PLAN_COLOR_MAP, PALETTE, PLAN

st.set_page_config(page_title="Paid User Deep Dive", page_icon="💎", layout="wide")
inject_light_theme_css()

st.title("Paid User Deep Dive")
st.caption("A dedicated view of the paid segment (Basic and Premium collapsed into a single "
           "Paid tier), with career outcome benchmarked against Free users for comparison.")

df, _ = load_and_clean()
paid = get_paid_only(df)
free = df[df[PLAN] == "Free"]

st.subheader("Paid Segment Snapshot")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Paid Users", f"{len(paid):,}")
c2.metric("Positive Outcome Rate, Paid", f"{(paid['Career Outcome']=='Positive').mean():.0%}")
c3.metric("Positive Outcome Rate, Free", f"{(free['Career Outcome']=='Positive').mean():.0%}")
c4.metric("Average Income Growth Percent, Paid", f"{paid['Income Growth Percent'].mean():.1f}%")

st.markdown("---")
st.subheader("Career Outcome: Free vs Paid, Side by Side")

comp = df.groupby([PLAN, "Career Outcome"]).size().reset_index(name="Count")
comp["Percent"] = comp.groupby(PLAN)["Count"].transform(lambda s: s / s.sum() * 100)
fig = px.bar(
    comp, x=PLAN, y="Percent", color="Career Outcome", barmode="stack",
    color_discrete_map=OUTCOME_COLOR_MAP,
    title="Career Outcome Distribution: Free vs Paid"
)
st.plotly_chart(style_fig(fig, height=420), use_container_width=True)

# Statistical comparison
free_pos = (free["Career Outcome"] == "Positive")
paid_pos = (paid["Career Outcome"] == "Positive")
contingency = pd.crosstab(df[PLAN], df["Career Outcome"] == "Positive")
chi2, p_val, dof, expected = stats.chi2_contingency(contingency)

st.markdown(
    f"""
    <div class="finding-box">
    A chi-square test of independence between Plan and a Positive career outcome gives
    chi-square = {chi2:.2f} with p = {p_val:.4f}.
    {"This difference is unlikely to be due to chance alone, meaning Paid and Free users have "
    "measurably different career outcome rates." if p_val < 0.05 else
    "This difference is not statistically significant at the conventional 0.05 threshold, so it "
    "should not be read as strong evidence that paying for a subscription itself changes career "
    "outcomes."}
    As with the mentor match finding in the Diagnostic tab, this is an observational association.
    Paid users may simply be more motivated to begin with, a selection effect rather than a
    guaranteed causal lift from paying.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("---")
st.subheader("Engagement Comparison: Free vs Paid")
compare_feats = ["Sessions Attended", "Messages Sent", "Mentor Match Score",
                  "Average Session Rating", "Months Active", "Confidence Score"]
feat_choice = st.selectbox("Compare a feature across Plan", compare_feats)
fig = px.box(
    df, x=PLAN, y=feat_choice, color=PLAN, color_discrete_map=PLAN_COLOR_MAP,
    title=f"{feat_choice} by Plan"
)
st.plotly_chart(style_fig(fig, height=420), use_container_width=True)

st.markdown("---")
st.subheader("Paid User Segments")
c5, c6 = st.columns(2)
with c5:
    fig = px.histogram(
        paid, x="Subscription Tier", color="Career Outcome", barmode="group",
        color_discrete_map=OUTCOME_COLOR_MAP,
        title="Career Outcome, Basic vs Premium (Within Paid)"
    )
    st.plotly_chart(style_fig(fig, height=380), use_container_width=True)
with c6:
    fig = px.scatter(
        paid, x="Months Active", y="Income Growth Percent", color="Career Outcome",
        color_discrete_map=OUTCOME_COLOR_MAP, opacity=0.6, trendline="ols",
        title="Tenure vs Income Growth, Paid Users Only"
    )
    st.plotly_chart(style_fig(fig, height=380), use_container_width=True)

st.markdown("---")
st.subheader("Paid Churn Overview")
st.caption("Churn is only defined for paid users, since Free users never subscribed and cannot "
           "churn from something they never joined.")
churn_rate = (paid["Churned"] == "Yes").mean()
c7, c8 = st.columns(2)
with c7:
    st.metric("Paid Churn Rate", f"{churn_rate:.1%}")
    churned_by_outcome = paid.groupby("Career Outcome")["Churned"].apply(lambda s: (s == "Yes").mean() * 100).reset_index()
    churned_by_outcome.columns = ["Career Outcome", "Churn Rate Percent"]
    fig = px.bar(
        churned_by_outcome, x="Career Outcome", y="Churn Rate Percent", color="Career Outcome",
        color_discrete_map=OUTCOME_COLOR_MAP, title="Paid Churn Rate by Career Outcome"
    )
    st.plotly_chart(style_fig(fig, height=360), use_container_width=True)
with c8:
    fig = px.histogram(
        paid, x="Days To Subscribe", nbins=30, color_discrete_sequence=[PALETTE["primary"]],
        title="Days To Subscribe Distribution, Paid Users"
    )
    st.plotly_chart(style_fig(fig, height=360), use_container_width=True)
