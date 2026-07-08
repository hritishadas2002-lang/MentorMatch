# MentorMatch UAE Analytics Dashboard

An interactive Streamlit dashboard analyzing MentorMatch, a UAE mentorship platform, across two
distinct business questions: what drives subscription conversion from Free to Paid, and what
drives positive career outcomes for mentees.

## Live Structure

```
app.py                                        Landing page and portfolio snapshot
pages/
  01_Data_Cleaning.py                         Before/after cleaning log, structural missingness
  02_Descriptive_Analytics.py                 Cross-tabs, correlation heatmap, leakage callout
  03_Diagnostic_Analytics.py                  UAE labor market driven diagnostic narrative
  04_Classification_Career_Outcome.py         KNN, Decision Tree, Random Forest, Gradient Boosting
  05_Regression_Income_Growth.py              VIF, OLS, Ridge, Lasso, Elastic Net with alpha slider
  06_Classification_Subscription_Conversion.py Free vs Paid conversion model
  07_Clustering_Engagement_Segments.py        K-Means, elbow, silhouette, PCA 3D, dendrogram
  08_Association_Rule_Mining.py               Apriori rule mining with interactive thresholds
  09_Paid_User_Deep_Dive.py                   Paid-only analytics, Free vs Paid comparison
  10_Findings_Recommendations.py              Synthesis and prescriptive recommendations
utils.py                                      Shared data loading, cleaning, styling helpers
data/mentormatch_raw.csv                      Source dataset
.streamlit/config.toml                        Forces the light theme
requirements.txt                              Python dependencies
notebook.ipynb                                Standalone exploratory analysis notebook
```

## Setup and Local Run

1. Create a virtual environment and install dependencies:
   ```
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
2. Run the app:
   ```
   streamlit run app.py
   ```
3. The app opens at `http://localhost:8501`. Use the sidebar to move between the ten pages.

## Deploying to Streamlit Community Cloud

1. Push this folder to a new GitHub repository (see the step by step upload guide below).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in, and click **New app**.
3. Select the repository, branch `main`, and main file path `app.py`.
4. Click **Deploy**. The `.streamlit/config.toml` file ensures the app renders in light theme
   regardless of the viewer's system theme.

## Data Dictionary

All raw column names use underscores; the dashboard renames every column to a spaced, Title Case
label so nothing shown to a user contains an underscore. The mapping lives in `utils.py`.

| Raw Column | Dashboard Column | Notes |
|---|---|---|
| respondent_id | Respondent ID | Unique per mentee, six duplicates removed during cleaning |
| age | Age | |
| gender | Gender | Male / Female |
| nationality_region | Nationality Region | Broad region grouping |
| emirate | Emirate | All seven emirates are represented |
| education_level | Education Level | |
| field_of_study | Field Of Study | |
| target_industry | Target Industry | |
| years_experience | Years Experience | |
| career_stage | Career Stage | |
| employment_status | Employment Status | |
| monthly_income_aed | Monthly Income AED | 9 missing values, median imputed |
| goal_type | Goal Type | |
| primary_challenge | Primary Challenge | |
| signup_channel | Signup Channel | |
| subscription_tier | Subscription Tier | Free / Basic / Premium |
| Plan (derived) | Plan | Free vs Paid, collapsing Basic and Premium into one paid tier |
| months_active | Months Active | |
| sessions_attended | Sessions Attended | |
| messages_sent | Messages Sent | |
| num_mentors | Number Of Mentors | |
| mentor_industry_match | Mentor Industry Match | Yes / No |
| mentor_match_score | Mentor Match Score | 0 to 100 |
| avg_session_rating | Average Session Rating | 9 missing values, median imputed |
| response_time_hours | Response Time Hours | |
| goals_completed | Goals Completed | Excluded from classification features, leakage |
| income_growth_pct | Income Growth Percent | Regression target in Tab 5, leakage in Tab 4 |
| skills_gained | Skills Gained | |
| confidence_score | Confidence Score | Included but flagged as a possible co-outcome |
| referred_friend | Referred Friend | |
| days_to_subscribe | Days To Subscribe | Structurally missing for Free users |
| churned | Churned | Structurally missing for Free users, relabeled |
| career_outcome | Career Outcome | Classification target in Tab 4, Positive / Limited |

## Methodology Notes

**Leakage.** Career Outcome is almost perfectly separated by Income Growth Percent and Goals
Completed, since Career Outcome was effectively derived from them. Both fields are excluded from
every model that predicts Career Outcome, and Income Growth Percent is used instead as its own
regression target.

**Structural missingness.** Free-tier mentees never subscribed, so Churned and Days To Subscribe
are undefined for them, not randomly missing. They are relabeled rather than imputed, and churn
analysis is scoped to paid users only.

**Confidence Score ambiguity.** It correlates with Income Growth Percent at r is approximately
0.79, so it may be reported after progress rather than before it. Tab 4 runs every classifier
twice, with and without this field, to make its contribution transparent rather than deciding the
question silently.

**Single paid tier.** Basic and Premium subscribers are combined into one Paid group throughout
the dashboard, since the business question is Free versus Paid conversion, not tier-by-tier
differences. Tab 9 still shows a Basic versus Premium breakdown within the paid segment for
context.

**Observational data.** Every driver discussed in this dashboard, including mentor match quality,
is a correlational finding from survey data, not a causal claim from a controlled experiment.
Selection effects, such as more motivated mentees seeking both better mentor matches and better
outcomes, are a plausible alternative explanation and are called out throughout.
