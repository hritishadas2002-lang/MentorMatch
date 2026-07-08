import streamlit as st
import pandas as pd
import plotly.express as px

from utils import load_raw, load_and_clean, inject_light_theme_css, style_fig, PALETTE

st.set_page_config(page_title="Data Cleaning", page_icon="🧹", layout="wide")
inject_light_theme_css()

st.title("Data Cleaning")
st.caption("Every fix below is shown with a before and after count, and structural missingness "
           "is documented as a finding rather than silently patched over.")

raw = load_raw()
clean, log = load_and_clean()

st.subheader("Raw Dataset Snapshot")
c1, c2, c3 = st.columns(3)
c1.metric("Raw Rows", f"{len(raw):,}")
c2.metric("Raw Columns", f"{raw.shape[1]}")
c3.metric("Clean Rows After Deduplication", f"{len(clean):,}")

st.markdown("---")
st.subheader("Cleaning Log (Expand Each Step)")

for step, before, after, note in log:
    with st.expander(f"{step}  —  before: {before}, after: {after}"):
        st.write(note)

st.markdown("---")
st.markdown(
    """
    <div class="finding-box">
    <b>Structural missingness is a finding, not a bug.</b> Every Free-tier mentee has a blank
    Churned status and Days To Subscribe value because those fields only make sense once someone
    has subscribed. Imputing them with a median or mode would invent a subscription event that
    never happened. Instead, Churned is explicitly relabeled as "Not Applicable (Free Tier)" and
    any churn modeling in this dashboard is scoped to paid users only.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("### Missingness Pattern by Subscription Tier")
missing_view = clean.copy()
missing_view["Days To Subscribe Missing"] = missing_view["Days To Subscribe"].isna()
grp = missing_view.groupby("Subscription Tier")["Days To Subscribe Missing"].mean().reset_index()
grp["Days To Subscribe Missing"] = grp["Days To Subscribe Missing"] * 100
fig = px.bar(
    grp, x="Subscription Tier", y="Days To Subscribe Missing",
    color="Subscription Tier", color_discrete_sequence=px.colors.qualitative.Prism,
    title="Percent of Rows with Missing Days To Subscribe, by Tier",
    labels={"Days To Subscribe Missing": "Percent Missing"}
)
fig.update_layout(showlegend=False)
st.plotly_chart(style_fig(fig, height=380), use_container_width=True)

st.markdown("### Column-Level Data Dictionary")
dtype_table = pd.DataFrame({
    "Column": clean.columns,
    "Data Type": [str(t) for t in clean.dtypes],
    "Missing Values": clean.isna().sum().values,
    "Missing Percent": (clean.isna().mean() * 100).round(2).values,
})
st.dataframe(dtype_table, use_container_width=True, height=420)

st.markdown("### Preview of Cleaned Data")
st.dataframe(clean.head(25), use_container_width=True)
