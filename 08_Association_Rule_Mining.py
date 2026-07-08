import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

from utils import load_and_clean, inject_light_theme_css, style_fig, PALETTE

st.set_page_config(page_title="Association Rule Mining", page_icon="🔗", layout="wide")
inject_light_theme_css()

st.title("Association Rule Mining")
st.caption("Categorical feature set only, with age and years of experience binned into "
           "readable ranges so they can be treated as pseudo-items.")

df, _ = load_and_clean()

st.markdown(
    """
    <div class="callout">
    <b>Apriori over FP-Growth.</b> With around 13 categorical items and roughly 1,350
    transactions, Apriori's candidate-generation cost is entirely manageable and its rules stay
    directly interpretable for a business audience. FP-Growth earns its keep at much larger
    item-set scale, which is not the situation here, so Apriori is used deliberately rather than
    picked arbitrarily.
    </div>
    """,
    unsafe_allow_html=True,
)


def band_age(a):
    if a <= 24:
        return "Age 18-24"
    if a <= 30:
        return "Age 25-30"
    if a <= 40:
        return "Age 31-40"
    return "Age 40+"


def band_exp(e):
    if e <= 2:
        return "Experience 0-2y"
    if e <= 5:
        return "Experience 3-5y"
    if e <= 10:
        return "Experience 6-10y"
    return "Experience 10y+"


ITEM_COLS = [
    "Goal Type", "Primary Challenge", "Career Stage", "Education Level", "Target Industry",
    "Mentor Industry Match", "Subscription Tier", "Career Outcome", "Employment Status",
    "Signup Channel", "Referred Friend",
]


@st.cache_data(show_spinner=True)
def build_transactions():
    tx = []
    for _, row in df.iterrows():
        items = [f"{c}: {row[c]}" for c in ITEM_COLS]
        items.append(band_age(row["Age"]))
        items.append(band_exp(row["Years Experience"]))
        tx.append(items)
    te = TransactionEncoder()
    te_ary = te.fit(tx).transform(tx)
    return pd.DataFrame(te_ary, columns=te.columns_)


tdf = build_transactions()

st.markdown("---")
st.subheader("Set Thresholds")
c1, c2 = st.columns(2)
with c1:
    min_support = st.slider("Minimum support", 0.02, 0.30, 0.05, 0.01)
with c2:
    min_confidence = st.slider("Minimum confidence", 0.30, 0.95, 0.50, 0.05)


@st.cache_data(show_spinner=True)
def mine_rules(_tdf, min_support, min_confidence):
    freq = apriori(_tdf, min_support=min_support, use_colnames=True)
    if freq.empty:
        return pd.DataFrame()
    rules = association_rules(freq, metric="confidence", min_threshold=min_confidence)
    rules["antecedents_str"] = rules["antecedents"].apply(lambda s: ", ".join(sorted(s)))
    rules["consequents_str"] = rules["consequents"].apply(lambda s: ", ".join(sorted(s)))
    return rules.sort_values("lift", ascending=False)


rules = mine_rules(tdf, min_support, min_confidence)

if rules.empty:
    st.warning("No rules found at these thresholds. Try lowering minimum support or confidence.")
else:
    st.info(f"{len(rules):,} rules found.")

    st.markdown("### Sortable, Filterable Rule Table")
    outcome_filter = st.text_input(
        "Filter rules by keyword (e.g. 'Limited', 'Visa', 'Career Switch')", value=""
    )
    display_rules = rules[
        ["antecedents_str", "consequents_str", "support", "confidence", "lift"]
    ].rename(columns={"antecedents_str": "If", "consequents_str": "Then",
                       "support": "Support", "confidence": "Confidence", "lift": "Lift"})
    if outcome_filter:
        mask = display_rules["If"].str.contains(outcome_filter, case=False) | \
               display_rules["Then"].str.contains(outcome_filter, case=False)
        display_rules = display_rules[mask]
    st.dataframe(display_rules.round(3).head(200), use_container_width=True, height=420)

    st.markdown("### Rule Network: Bubble Size Reflects Lift")
    top_rules = rules.head(25).copy()
    top_rules["rule_id"] = range(len(top_rules))
    fig = go.Figure()
    for _, row in top_rules.iterrows():
        fig.add_trace(go.Scatter(
            x=[row["support"]], y=[row["confidence"]],
            mode="markers",
            marker=dict(size=max(10, row["lift"] * 8), color=row["lift"],
                        colorscale="Blues", showscale=False, line=dict(width=1, color=PALETTE["text"])),
            text=f"If {row['antecedents_str']}<br>Then {row['consequents_str']}<br>Lift {row['lift']:.2f}",
            hoverinfo="text",
            showlegend=False,
        ))
    fig.update_layout(
        title="Top 25 Rules by Lift: Support vs Confidence (Bubble Size = Lift)",
        xaxis_title="Support", yaxis_title="Confidence"
    )
    st.plotly_chart(style_fig(fig, height=520, legend_bottom=False), use_container_width=True)

    st.markdown("---")
    st.subheader("Rules Leading to Limited Career Outcomes")
    limited_rules = rules[rules["consequents_str"] == "Career Outcome: Limited"].head(10)
    if not limited_rules.empty:
        show = limited_rules[["antecedents_str", "support", "confidence", "lift"]].rename(
            columns={"antecedents_str": "Condition", "support": "Support",
                     "confidence": "Confidence", "lift": "Lift"})
        st.dataframe(show.round(3), use_container_width=True)
        top_cond = limited_rules.iloc[0]
        st.markdown(
            f"""
            <div class="finding-box">
            The strongest rule pointing to a Limited career outcome is: if
            {top_cond['antecedents_str']}, then Career Outcome: Limited, with
            {top_cond['confidence']:.0%} confidence and a lift of {top_cond['lift']:.2f}. Rules
            like this turn the qualitative visa and networking friction discussed in the
            Diagnostic Analytics tab into something explorable and quantified.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.write("No rules at the current thresholds have Career Outcome: Limited as the sole consequent. "
                 "Try lowering the support or confidence sliders.")
