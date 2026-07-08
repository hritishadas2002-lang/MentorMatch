import streamlit as st
import pandas as pd
import plotly.express as px

from utils import load_and_clean, inject_light_theme_css, style_fig, PALETTE, OUTCOME_COLOR_MAP

st.set_page_config(page_title="Findings and Recommendations", page_icon="🧭", layout="wide")
inject_light_theme_css()

st.title("Findings and Prescriptive Recommendations")
st.caption("A synthesis across every tab, tied back to MentorMatch's two business questions: "
           "what drives subscription conversion, and what drives positive career outcomes.")

df, _ = load_and_clean()

st.subheader("What Genuinely Predicts Mentee Success")
st.markdown(
    """
    <div class="finding-box">
    After removing Income Growth Percent and Goals Completed as leakage, the Random Forest and
    Gradient Boosting models in Tab 4 consistently rank Mentor Match Score, Sessions Attended,
    and Response Time Hours near the top of feature importance. Confidence Score is predictive
    too, but the Tab 4 sensitivity analysis shows it carries meaningful independent signal beyond
    mere self-report, while still deserving caution as a possible co-outcome. Visa and sponsorship
    friction, examined in the Diagnostic tab and confirmed in the Tab 8 association rules, is a
    real structural barrier concentrated among South Asian and African nationality groups.
    </div>
    """,
    unsafe_allow_html=True,
)

st.subheader("What Predicts Subscription Conversion")
st.markdown(
    """
    <div class="finding-box">
    The Tab 6 conversion model relies most on Mentor Match Score, Signup Channel, and Referred
    Friend. Signup Channel and referral status are conversion-specific: they describe discovery
    and acquisition, not mentorship quality, and carry little relevance to career outcome.
    </div>
    """,
    unsafe_allow_html=True,
)

st.subheader("Where the Two Business Questions Overlap")
st.markdown(
    """
    <div class="callout">
    <b>Mentor Match Score is the standout overlap.</b> It is a top driver in both the career
    outcome model and the conversion model, and Tab 3 shows it moving Positive Outcome Rate and
    Paid Conversion Rate in the same direction. This makes mentor match quality a rare lever that
    plausibly benefits mentee value and platform revenue simultaneously, rather than trading one
    off against the other.
    </div>
    """,
    unsafe_allow_html=True,
)

overlap = df.groupby("Mentor Industry Match").agg(
    Positive_Rate=("Career Outcome", lambda s: (s == "Positive").mean() * 100),
    Paid_Rate=("Plan", lambda s: (s == "Paid").mean() * 100),
).reset_index().rename(columns={"Positive_Rate": "Positive Outcome Rate", "Paid_Rate": "Paid Rate"})
fig = px.bar(
    overlap.melt(id_vars="Mentor Industry Match", var_name="Metric", value_name="Percent"),
    x="Mentor Industry Match", y="Percent", color="Metric", barmode="group",
    color_discrete_sequence=[PALETTE["primary"], PALETTE["accent"]],
    title="The Overlap Metric: Mentor Industry Match Drives Both Outcomes"
)
st.plotly_chart(style_fig(fig, height=400), use_container_width=True)

st.markdown("---")
st.subheader("Prescriptive Recommendations")
st.markdown(
    """
    1. **Proactive mentor rematching.** Flag mentees with a Mentor Match Score in the bottom
       quartile for rematching outreach. Tab 4 and Tab 6 both show this score among the strongest
       drivers of career outcome and conversion, so it is a high-leverage, low-ambiguity lever.
    2. **Segment-specific messaging using the Tab 7 clusters.** Low-engagement segments identified
       through K-Means and validated with hierarchical clustering are candidates for targeted
       nudge campaigns, such as reminders to book a session or message a mentor, before they
       disengage entirely.
    3. **Visa and sponsorship support content.** Given the concentration of Visa / Sponsorship as
       a primary challenge among South Asian and African nationality groups, MentorMatch could
       build a dedicated content track or mentor specialization around UAE sponsorship processes.
    4. **Treat Confidence Score as a monitoring metric, not a lever.** Because of its ambiguous
       causal direction, use it to identify mentees who may need encouragement rather than as a
       target to directly optimize for.
    5. **Re-run the Tab 8 association rules periodically.** As the mentee base grows, rules such
       as the ones linking Visa / Sponsorship and Career Switch goals to Limited outcomes should
       be re-checked for support and confidence drift.
    """
)

st.markdown("---")
st.subheader("Limitations")
st.markdown(
    """
    <div class="callout">
    This is observational survey data, not a randomized experiment. A mentor match "predicting"
    income growth is a correlation that could reflect selection effects, for example more
    motivated mentees both seeking better mentor matches and independently achieving more, rather
    than a discovered lever guaranteed to work if forced onto other mentees. Sample sizes for some
    cross-tabulated subgroups, such as specific nationality by emirate combinations, are small
    enough that individual percentages should be read as directional rather than precise. Career
    outcome and income growth are self-reported, which introduces its own reporting bias.
    </div>
    """,
    unsafe_allow_html=True,
)
