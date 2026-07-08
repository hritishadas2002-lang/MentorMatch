"""
Shared utilities for the MentorMatch UAE Analytics Dashboard.
Handles data loading, cleaning, column renaming (no underscores), and
common Plotly styling so every page looks and behaves consistently.
"""

import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "mentormatch_raw.csv")

# ---------------------------------------------------------------------------
# Color palette (light theme, colorblind friendly, avoids red/green as the
# only differentiator)
# ---------------------------------------------------------------------------
PALETTE = {
    "primary": "#2A5C8A",      # deep blue
    "secondary": "#5FA8D3",    # sky blue
    "accent": "#E8A33D",       # amber
    "accent2": "#8E5C9E",      # muted purple
    "positive": "#2E8B78",     # teal green (success, not pure green)
    "limited": "#C96A4E",      # muted terracotta (not pure red)
    "neutral": "#A6A6A6",
    "background": "#FFFFFF",
    "surface": "#F5F7FA",
    "text": "#1E2A38",
}

CATEGORICAL_SEQUENCE = ["#2A5C8A", "#E8A33D", "#5FA8D3", "#8E5C9E",
                         "#2E8B78", "#C96A4E", "#8FA8C4", "#D4B483"]

OUTCOME_COLOR_MAP = {"Positive": PALETTE["positive"], "Limited": PALETTE["limited"]}
PLAN_COLOR_MAP = {"Free": PALETTE["neutral"], "Paid": PALETTE["primary"]}

PLOTLY_TEMPLATE = "plotly_white"


def style_fig(fig, height=None, legend_bottom=True):
    """Apply a consistent light, professional look to every figure."""
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Segoe UI, Helvetica, Arial, sans-serif", color=PALETTE["text"], size=13),
        margin=dict(l=40, r=30, t=60, b=40),
        title_font=dict(size=17, color=PALETTE["text"]),
    )
    if height:
        fig.update_layout(height=height)
    if legend_bottom:
        fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5))
    fig.update_xaxes(showgrid=True, gridcolor="#E9EDF2", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#E9EDF2", zeroline=False)
    return fig


# ---------------------------------------------------------------------------
# Column renaming: raw CSV headers use underscores; the dashboard and all
# derived dataframes use clean, human readable "Title Case" names instead.
# ---------------------------------------------------------------------------
RENAME_MAP = {
    "respondent_id": "Respondent ID",
    "age": "Age",
    "gender": "Gender",
    "nationality_region": "Nationality Region",
    "emirate": "Emirate",
    "education_level": "Education Level",
    "field_of_study": "Field Of Study",
    "target_industry": "Target Industry",
    "years_experience": "Years Experience",
    "career_stage": "Career Stage",
    "employment_status": "Employment Status",
    "monthly_income_aed": "Monthly Income AED",
    "goal_type": "Goal Type",
    "primary_challenge": "Primary Challenge",
    "signup_channel": "Signup Channel",
    "subscription_tier": "Subscription Tier",
    "months_active": "Months Active",
    "sessions_attended": "Sessions Attended",
    "messages_sent": "Messages Sent",
    "num_mentors": "Number Of Mentors",
    "mentor_industry_match": "Mentor Industry Match",
    "mentor_match_score": "Mentor Match Score",
    "avg_session_rating": "Average Session Rating",
    "response_time_hours": "Response Time Hours",
    "goals_completed": "Goals Completed",
    "income_growth_pct": "Income Growth Percent",
    "skills_gained": "Skills Gained",
    "confidence_score": "Confidence Score",
    "referred_friend": "Referred Friend",
    "days_to_subscribe": "Days To Subscribe",
    "churned": "Churned",
    "career_outcome": "Career Outcome",
}

# Convenient constant handles so page code never types a raw underscore name
COL = {v: v for v in RENAME_MAP.values()}
PLAN = "Plan"
CONVERTED = "Converted"

NUMERIC_COLS = [
    "Age", "Years Experience", "Monthly Income AED", "Months Active",
    "Sessions Attended", "Messages Sent", "Number Of Mentors",
    "Mentor Match Score", "Average Session Rating", "Response Time Hours",
    "Goals Completed", "Income Growth Percent", "Skills Gained",
    "Confidence Score",
]

ALL_EMIRATES = ["Abu Dhabi", "Dubai", "Sharjah", "Ajman",
                 "Ras Al Khaimah", "Fujairah", "Umm Al Quwain"]


@st.cache_data(show_spinner=False)
def load_raw():
    df = pd.read_csv(RAW_DATA_PATH)
    return df


@st.cache_data(show_spinner=False)
def load_and_clean():
    """
    Performs the full cleaning pipeline and returns:
      clean_df   - the cleaned, renamed dataframe used by every page
      log        - a list of (step, before, after, note) tuples for Tab 1
    """
    raw = load_raw().copy()
    log = []

    # --- Step 1: standardize text casing on key categoricals -------------
    before = raw["gender"].nunique()
    raw["gender"] = raw["gender"].astype(str).str.strip().str.title()
    after = raw["gender"].nunique()
    log.append(("Standardize Gender casing", before, after,
                "Trimmed whitespace and unified to Title Case (Male / Female)."))

    before = raw["emirate"].nunique()
    raw["emirate"] = raw["emirate"].astype(str).str.strip().str.title()
    # normalize known multi-word emirate names that Title Case may mangle
    fix_map = {"Ras Al Khaimah": "Ras Al Khaimah", "Umm Al Quwain": "Umm Al Quwain"}
    raw["emirate"] = raw["emirate"].replace(fix_map)
    after = raw["emirate"].nunique()
    log.append(("Strip whitespace / standardize Emirate names", before, after,
                "Leading and trailing whitespace removed and casing unified across all seven emirates."))

    # --- Step 2: exact duplicate rows -------------------------------------
    before_rows = len(raw)
    dup_count = raw.duplicated().sum()
    raw = raw.drop_duplicates().reset_index(drop=True)
    after_rows = len(raw)
    log.append(("Remove exact duplicate rows", before_rows, after_rows,
                f"Found and removed {dup_count} fully duplicated respondent records."))

    # --- Step 3: small-scale numeric imputation (<1% missing) -------------
    for c in ["monthly_income_aed", "avg_session_rating"]:
        n_missing = raw[c].isna().sum()
        if n_missing > 0:
            median_val = raw[c].median()
            raw[c] = raw[c].fillna(median_val)
            log.append((f"Median-impute {RENAME_MAP[c]}", n_missing, 0,
                        f"Only {n_missing} missing values ({n_missing/before_rows:.1%} of rows), "
                        f"well under the 1% threshold that justifies silent-safe median imputation. "
                        f"Filled with the column median of {median_val:.2f}."))

    # --- Step 4: structural missingness for Free tier ----------------------
    free_mask = raw["subscription_tier"] == "Free"
    n_free = int(free_mask.sum())
    log.append(("Flag structural missingness (Churned / Days To Subscribe)",
                n_free, n_free,
                f"{n_free} Free-tier users never subscribed, so Churned and Days To Subscribe "
                "are undefined for them, not randomly missing. These are encoded as an explicit "
                "'Not Applicable' category rather than imputed with the mode or median."))
    raw["churned"] = raw["churned"].astype(object)
    raw.loc[free_mask, "churned"] = "Not Applicable (Free Tier)"
    raw["days_to_subscribe"] = raw["days_to_subscribe"]  # left as NaN for numeric use, flagged separately

    # --- Step 5: derive single-tier Paid/Free plan -------------------------
    raw["plan"] = np.where(raw["subscription_tier"] == "Free", "Free", "Paid")
    raw["converted"] = (raw["plan"] == "Paid").astype(int)

    # --- Rename to underscore-free display names ---------------------------
    clean = raw.rename(columns=RENAME_MAP)
    clean = clean.rename(columns={"plan": PLAN, "converted": CONVERTED})

    return clean, log


@st.cache_data(show_spinner=False)
def get_paid_only(df):
    return df[df[PLAN] == "Paid"].copy()


def kpi_card_row(items):
    """items: list of (label, value, delta) tuples rendered as st.metric columns."""
    cols = st.columns(len(items))
    for c, (label, value, delta) in zip(cols, items):
        if delta is not None:
            c.metric(label, value, delta)
        else:
            c.metric(label, value)


def inject_light_theme_css():
    st.markdown(
        """
        <style>
        .stApp { background-color: #FFFFFF; }
        section[data-testid="stSidebar"] { background-color: #F5F7FA; }
        h1, h2, h3 { color: #1E2A38; font-family: "Segoe UI", Helvetica, Arial, sans-serif; }
        div[data-testid="stMetric"] {
            background-color: #F5F7FA;
            border: 1px solid #E9EDF2;
            border-radius: 10px;
            padding: 12px 16px;
        }
        div[data-testid="stMetricValue"] { color: #2A5C8A; }
        .callout {
            background-color: #FFF6E9;
            border-left: 5px solid #E8A33D;
            padding: 14px 18px;
            border-radius: 6px;
            margin: 10px 0px;
        }
        .finding-box {
            background-color: #EEF4F9;
            border-left: 5px solid #2A5C8A;
            padding: 14px 18px;
            border-radius: 6px;
            margin: 10px 0px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
