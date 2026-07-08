import streamlit as st
import plotly.express as px

from utils import (
    load_and_clean, inject_light_theme_css, style_fig, kpi_card_row,
    PALETTE, PLAN_COLOR_MAP, OUTCOME_COLOR_MAP, PLAN, ALL_EMIRATES
)

st.set_page_config(
    page_title="MentorMatch UAE Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_light_theme_css()

df, log = load_and_clean()

st.title("MentorMatch UAE Analytics Dashboard")
st.caption(
    "MentorMatch connects mentees with mentors across the UAE. This dashboard answers two "
    "separate business questions: what drives subscription conversion from Free to Paid, "
    "and what drives positive career outcomes for mentees. Use the pages in the sidebar to "
    "move through data cleaning, descriptive and diagnostic analytics, four modeling "
    "workstreams, and prescriptive recommendations."
)

st.markdown("---")

st.subheader("Portfolio Snapshot")

n_total = len(df)
n_paid = int((df[PLAN] == "Paid").sum())
n_free = n_total - n_paid
pos_rate = (df["Career Outcome"] == "Positive").mean()

kpi_card_row([
    ("Total Mentees", f"{n_total:,}", None),
    ("Paid Users", f"{n_paid:,}", f"{n_paid/n_total:.0%} of base"),
    ("Free Users", f"{n_free:,}", f"{n_free/n_total:.0%} of base"),
    ("Positive Career Outcome Rate", f"{pos_rate:.0%}", None),
])

col1, col2 = st.columns(2)

with col1:
    plan_counts = df[PLAN].value_counts().reset_index()
    plan_counts.columns = ["Plan", "Count"]
    fig = px.pie(
        plan_counts, names="Plan", values="Count", hole=0.55,
        color="Plan", color_discrete_map=PLAN_COLOR_MAP,
        title="Free vs Paid Split (Single Paid Tier)"
    )
    fig.update_traces(textinfo="percent+label")
    st.plotly_chart(style_fig(fig, height=380), use_container_width=True)

with col2:
    emirate_counts = df["Emirate"].value_counts().reindex(ALL_EMIRATES).reset_index()
    emirate_counts.columns = ["Emirate", "Count"]
    fig = px.bar(
        emirate_counts, x="Emirate", y="Count", color="Emirate",
        color_discrete_sequence=px.colors.qualitative.Prism,
        title="Mentees by Emirate (All Seven Represented)"
    )
    fig.update_layout(showlegend=False)
    st.plotly_chart(style_fig(fig, height=380), use_container_width=True)

st.markdown(
    """
    <div class="finding-box">
    <b>How to read this dashboard.</b> Career outcome analysis (Tabs 2 through 5) deliberately
    excludes Income Growth Percent and Goals Completed from its predictive feature sets because
    those two fields define the outcome label itself. Subscription conversion analysis (Tab 6) is a
    separate business question with its own feature set. Where the two questions share a driver,
    such as mentor match quality, that overlap is called out explicitly rather than assumed.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("### Navigate using the sidebar")
st.write(
    "1. Data Cleaning &nbsp;&nbsp; 2. Descriptive Analytics &nbsp;&nbsp; 3. Diagnostic Analytics "
    "&nbsp;&nbsp; 4. Classification: Career Outcome &nbsp;&nbsp; 5. Regression: Income Growth "
    "&nbsp;&nbsp; 6. Classification: Subscription Conversion &nbsp;&nbsp; 7. Clustering: Engagement "
    "Segments &nbsp;&nbsp; 8. Association Rule Mining &nbsp;&nbsp; 9. Paid User Deep Dive "
    "&nbsp;&nbsp; 10. Findings and Recommendations"
)
