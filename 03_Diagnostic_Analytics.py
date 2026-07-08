import streamlit as st
import pandas as pd
import plotly.express as px

from utils import load_and_clean, inject_light_theme_css, style_fig, OUTCOME_COLOR_MAP

st.set_page_config(page_title="Diagnostic Analytics", page_icon="🔍", layout="wide")
inject_light_theme_css()

st.title("Diagnostic Analytics")
st.caption("Why does career outcome vary the way it does? This page connects patterns in the "
           "data to documented features of the UAE labor market.")

df, _ = load_and_clean()

st.subheader("Career Stage by Primary Challenge")
tab_a, tab_b = st.tabs(["Heatmap of Positive Outcome Rate", "Respondent Volume"])

pivot_rate = pd.crosstab(df["Career Stage"], df["Primary Challenge"],
                          values=(df["Career Outcome"] == "Positive").astype(int), aggfunc="mean") * 100
pivot_n = pd.crosstab(df["Career Stage"], df["Primary Challenge"])

with tab_a:
    fig = px.imshow(
        pivot_rate.round(1), text_auto=True, color_continuous_scale="Blues", aspect="auto",
        title="Positive Career Outcome Rate (Percent) by Career Stage and Primary Challenge"
    )
    st.plotly_chart(style_fig(fig, height=450, legend_bottom=False), use_container_width=True)

with tab_b:
    fig = px.imshow(
        pivot_n, text_auto=True, color_continuous_scale="Oranges", aspect="auto",
        title="Number of Respondents by Career Stage and Primary Challenge"
    )
    st.plotly_chart(style_fig(fig, height=450, legend_bottom=False), use_container_width=True)

n_visa = int((df["Primary Challenge"] == "Visa / Sponsorship").sum())
visa_by_nat = (
    df[df["Primary Challenge"] == "Visa / Sponsorship"]["Nationality Region"]
    .value_counts(normalize=True).mul(100).round(1)
)

st.markdown(
    f"""
    <div class="finding-box">
    <b>Visa and sponsorship friction.</b> {n_visa} respondents named Visa / Sponsorship as their
    primary challenge. Within that group, the largest shares come from
    {", ".join(f"{idx} ({val}%)" for idx, val in visa_by_nat.head(3).items())}.
    This lines up with how UAE employment works: most private-sector jobs are tied to an
    employer-sponsored work permit administered through the Ministry of Human Resources and
    Emiratisation, so changing jobs or staying employed is structurally harder for expatriates
    than for nationals. Documented UAE labor research also finds that pay gaps by nationality
    persist even within the same occupation, which compounds visa-driven career friction for
    South Asian and African respondents in particular.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("---")
st.subheader("Does Mentor Fit Drive Mentee Success, Independent of Effort?")

col1, col2 = st.columns(2)
with col1:
    fig = px.scatter(
        df, x="Mentor Match Score", y="Income Growth Percent", color="Mentor Industry Match",
        trendline="ols", opacity=0.55,
        color_discrete_sequence=["#C96A4E", "#2E8B78"],
        title="Mentor Match Score vs Income Growth Percent"
    )
    st.plotly_chart(style_fig(fig, height=400), use_container_width=True)

with col2:
    fig = px.scatter(
        df, x="Sessions Attended", y="Income Growth Percent", color="Mentor Industry Match",
        trendline="ols", opacity=0.55,
        color_discrete_sequence=["#C96A4E", "#2E8B78"],
        title="Sessions Attended vs Income Growth Percent"
    )
    st.plotly_chart(style_fig(fig, height=400), use_container_width=True)

corr_match_income = df["Mentor Match Score"].corr(df["Income Growth Percent"])
corr_sessions_income = df["Sessions Attended"].corr(df["Income Growth Percent"])
match_by_industry = df.groupby("Mentor Industry Match")["Income Growth Percent"].mean()

st.markdown(
    f"""
    <div class="callout">
    Mentor Match Score correlates with Income Growth Percent at r = {corr_match_income:.2f}, while
    raw Sessions Attended correlates at r = {corr_sessions_income:.2f}. Mentees with an
    industry-matched mentor average {match_by_industry.get('Yes', float('nan')):.1f} percent income
    growth versus {match_by_industry.get('No', float('nan')):.1f} percent for those without one.
    Mentor fit appears to matter above and beyond simple attendance, though this is still an
    observational association, not a controlled experiment.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("---")
st.subheader("Where Conversion Drivers and Success Drivers Overlap")
overlap = df.groupby("Mentor Industry Match").agg(
    Positive_Outcome_Rate=("Career Outcome", lambda s: (s == "Positive").mean() * 100),
    Paid_Rate=("Plan", lambda s: (s == "Paid").mean() * 100),
).reset_index().rename(columns={"Positive_Outcome_Rate": "Positive Outcome Rate",
                                  "Paid_Rate": "Paid Conversion Rate"})
overlap_melt = overlap.melt(id_vars="Mentor Industry Match", var_name="Metric", value_name="Percent")
fig = px.bar(
    overlap_melt, x="Mentor Industry Match", y="Percent", color="Metric", barmode="group",
    color_discrete_sequence=["#2A5C8A", "#E8A33D"],
    title="Mentor Industry Match: Career Outcome Rate vs Paid Conversion Rate"
)
st.plotly_chart(style_fig(fig, height=400), use_container_width=True)

st.markdown(
    """
    <div class="finding-box">
    <b>Business takeaway.</b> Mentor industry match moves both metrics in the same direction,
    which makes it a rare lever that plausibly benefits mentee outcomes and platform revenue at
    once. This overlap is revisited quantitatively with feature importance in Tabs 4 and 6, and
    turned into a concrete recommendation in the Findings tab.
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("Sources referenced in this narrative"):
    st.markdown(
        """
        - UAE Government, *Labour Market Data*, u.ae — overview of the UAE's employer-sponsored
          work permit system administered by the Ministry of Human Resources and Emiratisation.
        - *The United Arab Emirates' Labour Market: An Overview*, LSE Middle East Centre report —
          documented wage disparities by nationality persisting within the same occupation.
        - Qureos, *The UAE Labor Market: Key Facts and Figures* (2026) — Emiratisation quota
          requirements and skill-based hiring trends shaping expatriate employment conditions.
        """
    )
