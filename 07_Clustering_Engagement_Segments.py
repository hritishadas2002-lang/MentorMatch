import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import linkage, fcluster

from utils import load_and_clean, inject_light_theme_css, style_fig, PALETTE, CATEGORICAL_SEQUENCE

st.set_page_config(page_title="Clustering: Engagement Segments", page_icon="🧩", layout="wide")
inject_light_theme_css()

st.title("Clustering: Mentee Engagement Segments")
st.caption("Behavioral and engagement features only. Demographics are deliberately excluded "
           "since K-Means needs continuous, Euclidean-meaningful features, and mixing in "
           "one-hot demographics would distort distances.")

df, _ = load_and_clean()

FEATURES = [
    "Months Active", "Sessions Attended", "Messages Sent", "Number Of Mentors",
    "Mentor Match Score", "Average Session Rating", "Goals Completed", "Skills Gained",
    "Confidence Score", "Response Time Hours",
]

st.markdown(
    """
    <div class="callout">
    Nationality, industry, and other categorical demographics are left out of this clustering
    feature set on purpose. A separate demographic segmentation would need a distance metric
    built for mixed or categorical data, such as k-modes or Gower distance, which is out of scope
    here but worth naming as a limitation of a pure K-Means approach.
    </div>
    """,
    unsafe_allow_html=True,
)

X = df[FEATURES].astype(float)
scaler = StandardScaler()
Xs = scaler.fit_transform(X)
st.caption("Months Active ranges roughly 0 to 24 while Mentor Match Score ranges up to 100, so "
           "StandardScaler is applied before clustering; otherwise the larger-range feature would "
           "dominate distance calculations.")


@st.cache_data(show_spinner=True)
def compute_elbow_silhouette(_Xs):
    ks = list(range(2, 16))
    inertias, sils = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(_Xs)
        inertias.append(km.inertia_)
        sils.append(silhouette_score(_Xs, km.labels_))
    return ks, inertias, sils


ks, inertias, sils = compute_elbow_silhouette(Xs)

st.markdown("---")
st.subheader("Choosing K: Elbow Method and Silhouette Analysis Together")
c1, c2 = st.columns(2)
with c1:
    fig = px.line(x=ks, y=inertias, markers=True, title="Elbow Method: Inertia by K",
                   labels={"x": "K", "y": "Inertia"})
    fig.update_traces(line_color=PALETTE["primary"])
    st.plotly_chart(style_fig(fig, height=380, legend_bottom=False), use_container_width=True)
with c2:
    fig = px.line(x=ks, y=sils, markers=True, title="Silhouette Score by K",
                   labels={"x": "K", "y": "Silhouette Score"})
    fig.update_traces(line_color=PALETTE["accent"])
    st.plotly_chart(style_fig(fig, height=380, legend_bottom=False), use_container_width=True)

best_k_sil = ks[int(np.argmax(sils))]
st.markdown(
    f"""
    <div class="finding-box">
    The elbow plot bends gradually rather than showing one sharp kink, which makes it ambiguous
    on its own. Silhouette score peaks at K = {best_k_sil}, and the elbow curve also flattens
    noticeably in that same range, so the two methods agree closely enough to justify choosing
    K = {best_k_sil} as the final segment count, rather than reading the elbow's visual kink alone.
    </div>
    """,
    unsafe_allow_html=True,
)

k_final = st.slider("Final number of segments (K)", min_value=2, max_value=8, value=int(best_k_sil))

km_final = KMeans(n_clusters=k_final, n_init=10, random_state=42).fit(Xs)
df_clustered = df.copy()
df_clustered["Segment"] = [f"Segment {i+1}" for i in km_final.labels_]

st.markdown("---")
st.subheader("3D Visualization via PCA")
pca = PCA(n_components=3, random_state=42)
pcs = pca.fit_transform(Xs)
var_explained = pca.explained_variance_ratio_
pc_df = pd.DataFrame(pcs, columns=["PC1", "PC2", "PC3"])
pc_df["Segment"] = df_clustered["Segment"].values

fig = px.scatter_3d(
    pc_df, x="PC1", y="PC2", z="PC3", color="Segment",
    color_discrete_sequence=CATEGORICAL_SEQUENCE,
    title="Mentee Segments in 3D PCA Space",
    opacity=0.75,
)
st.plotly_chart(style_fig(fig, height=600), use_container_width=True)
st.caption(
    f"Raw data has {len(FEATURES)} dimensions, which cannot be plotted directly, so the three "
    f"principal components shown here explain {var_explained.sum():.0%} of total variance "
    f"(PC1: {var_explained[0]:.0%}, PC2: {var_explained[1]:.0%}, PC3: {var_explained[2]:.0%}). "
    "This visualization is a useful approximation of the cluster structure, not a lossless view of it."
)

st.markdown("---")
st.subheader("Segment Profiles")
profile = df_clustered.groupby("Segment")[FEATURES].mean().round(1)
st.dataframe(profile, use_container_width=True)

seg_counts = df_clustered["Segment"].value_counts().reset_index()
seg_counts.columns = ["Segment", "Count"]
fig = px.bar(seg_counts, x="Segment", y="Count", color="Segment",
             color_discrete_sequence=CATEGORICAL_SEQUENCE, title="Mentees per Segment")
fig.update_layout(showlegend=False)
st.plotly_chart(style_fig(fig, height=350), use_container_width=True)

fig = px.line_polar(
    profile.reset_index().melt(id_vars="Segment", var_name="Feature", value_name="Value"),
    r="Value", theta="Feature", color="Segment", line_close=True,
    color_discrete_sequence=CATEGORICAL_SEQUENCE,
    title="Segment Profile Radar (Raw Averages)"
)
st.plotly_chart(style_fig(fig, height=500), use_container_width=True)

st.markdown("---")
st.subheader("Validation: Hierarchical Clustering on the Same Features")
st.write(
    "A dendrogram is computed on a random sample of 300 mentees, since hierarchical clustering "
    "does not scale as cleanly as K-Means to the full dataset, and cut at the same K to check "
    "whether it broadly agrees with the K-Means segmentation."
)
sample_idx = np.random.RandomState(42).choice(len(Xs), size=min(300, len(Xs)), replace=False)
Xs_sample = Xs[sample_idx]
Z = linkage(Xs_sample, method="ward")

fig = ff.create_dendrogram(Xs_sample, orientation="bottom", linkagefun=lambda x: Z)
fig.update_layout(title="Hierarchical Clustering Dendrogram (Sample of 300 Mentees, Ward Linkage)")
fig.update_xaxes(showticklabels=False)
st.plotly_chart(style_fig(fig, height=450, legend_bottom=False), use_container_width=True)

hier_labels = fcluster(Z, t=k_final, criterion="maxclust")
hier_km_labels = km_final.labels_[sample_idx]
agreement_table = pd.crosstab(
    pd.Series(hier_km_labels, name="K-Means Segment"),
    pd.Series(hier_labels, name="Hierarchical Cluster")
)
st.write("Cross-tabulation of K-Means segments versus hierarchical clusters on the same sample:")
st.dataframe(agreement_table, use_container_width=True)
st.markdown(
    """
    <div class="finding-box">
    If each K-Means segment lines up predominantly with one hierarchical cluster in the table
    above, that agreement strengthens confidence that these segments reflect real structure in
    mentee engagement rather than an artifact of K-Means' spherical-cluster assumption. Where the
    two methods disagree, treat that segment boundary as softer and less actionable.
    </div>
    """,
    unsafe_allow_html=True,
)
