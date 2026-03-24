"""
IntegritIQ — Kickback Anomaly Detection Dashboard
Upload an Excel file -> Run 4 anomaly detectors -> View analytics + interactive graph
"""

import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
import plotly.graph_objects as go
import plotly.express as px
from collections import defaultdict
from sklearn.metrics import confusion_matrix, precision_score, recall_score, accuracy_score
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler
from scipy.stats import binom
import warnings, io, tempfile, os

warnings.filterwarnings("ignore")

try:
    from pyvis.network import Network
    PYVIS_AVAILABLE = True
except ImportError:
    PYVIS_AVAILABLE = False

import streamlit.components.v1 as components

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG + CSS
# ═══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="IntegritIQ — Kickback Detection",
    layout="wide",
    page_icon="\U0001F50D",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container { padding-top: 1rem; }
    div[data-testid="stMetricValue"] { font-size: 1.6rem; font-weight: 700; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        height: 45px; border-radius: 6px;
        padding: 0 20px; font-weight: 600;
    }
    .legend-dot {
        display: inline-block; width: 12px; height: 12px;
        border-radius: 50%; margin-right: 6px; vertical-align: middle;
    }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════════

FROM_COL = "ReferringProviderID"
TO_COL = "RenderingProviderID"

COLOR_LOOP = "#e74c3c"
COLOR_FIN = "#f39c12"
COLOR_HUB = "#9b59b6"
COLOR_EDGE = "#2ecc71"
COLOR_MULTI = "#e67e22"
COLOR_NORMAL = "#5dade2"

# ═══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def load_data(file_bytes):
    raw_df = pd.read_excel(io.BytesIO(file_bytes))
    df = raw_df.copy()
    df["RecordID"] = df.index
    df[FROM_COL] = df[FROM_COL].astype(str).str.strip()
    df[TO_COL] = df[TO_COL].astype(str).str.strip()
    df["ChargeAmount"] = pd.to_numeric(df["ChargeAmount"], errors="coerce")
    df["AllowedAmount"] = pd.to_numeric(df["AllowedAmount"], errors="coerce")
    df["PaidAmount"] = pd.to_numeric(df["PaidAmount"], errors="coerce")
    df["ClaimDate"] = pd.to_datetime(df["ClaimDate"], errors="coerce")
    df["YearMonth"] = df["ClaimDate"].dt.to_period("M")
    return raw_df, df

# ═══════════════════════════════════════════════════════════════════════════════
# DETECTION FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def detect_loops(df, min_edge_recs=20):
    def canonicalize(cyc_tuple):
        mn = min(cyc_tuple)
        idx = cyc_tuple.index(mn)
        return cyc_tuple[idx:] + cyc_tuple[:idx]

    G = nx.DiGraph()
    edge_to_recs = defaultdict(list)
    for _, row in df.iterrows():
        s, d, rid = row[FROM_COL], row[TO_COL], row["RecordID"]
        edge_to_recs[(s, d)].append(rid)
        if not G.has_edge(s, d):
            G.add_edge(s, d)

    G_tier = nx.DiGraph()
    for (u, v), recs in edge_to_recs.items():
        if len(recs) >= min_edge_recs:
            G_tier.add_edge(u, v)

    cycle_meta = {}
    for scc in nx.strongly_connected_components(G_tier):
        if len(scc) <= 1:
            continue
        for cyc in nx.simple_cycles(G_tier.subgraph(scc).copy()):
            canon = canonicalize(tuple(cyc))
            if canon in cycle_meta:
                continue
            edges = [(canon[j], canon[(j + 1) % len(canon)]) for j in range(len(canon))]
            edge_counts = [len(edge_to_recs.get(e, [])) for e in edges]
            rep = min(edge_counts) if edge_counts else 0
            if rep <= 1:
                continue
            rids = []
            for e in edges:
                rids.extend(edge_to_recs.get(e, []))
            cycle_meta[canon] = {"size": len(canon), "repeat": rep, "rids": rids}

    rec_to_cycle = defaultdict(list)
    for canon, meta in cycle_meta.items():
        for rid in meta["rids"]:
            rec_to_cycle[rid].append(meta)

    df["LoopAnomaly"] = 0
    df["LoopSize"] = 0
    for idx, row in df.iterrows():
        rid = row["RecordID"]
        if rid in rec_to_cycle:
            best = max(rec_to_cycle[rid], key=lambda x: x["repeat"])
            df.at[idx, "LoopAnomaly"] = 1
            df.at[idx, "LoopSize"] = best["size"]

    def label(row):
        if row["LoopAnomaly"] == 0:
            return ""
        if row["LoopSize"] == 2:
            return "Reciprocal Anomaly"
        if row["LoopSize"] == 3:
            return "Triad Anomaly"
        return "Loop Anomaly"

    df["loop_label"] = df.apply(label, axis=1)
    return df, G, edge_to_recs, cycle_meta


def detect_financial(df):
    df["charge_allowed_ratio"] = df["ChargeAmount"] / df["AllowedAmount"].replace(0, np.nan)
    df["flag_financial"] = 0
    for svc in df["ServiceType"].unique():
        mask = df["ServiceType"] == svc
        vals = df.loc[mask, "charge_allowed_ratio"]
        q1, q3 = vals.quantile(0.25), vals.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outlier = mask & (
            (df["charge_allowed_ratio"] < lower) | (df["charge_allowed_ratio"] > upper)
        )
        df.loc[outlier, "flag_financial"] = 1
    df["financial_label"] = np.where(df["flag_financial"] == 1, "Financial Anomaly", "")
    return df


def _otsu_threshold(scores):
    """Otsu's method: find threshold maximizing between-class variance."""
    sorted_s = np.sort(scores)
    n = len(sorted_s)
    best_t, best_var = sorted_s[0], -1
    for i in range(1, n):
        w0, w1 = i / n, (n - i) / n
        if w0 == 0 or w1 == 0:
            continue
        m0 = sorted_s[:i].mean()
        m1 = sorted_s[i:].mean()
        v = w0 * w1 * (m0 - m1) ** 2
        if v > best_var:
            best_var = v
            best_t = sorted_s[i]
    return best_t


def detect_hub(df):
    """Exact star subgraph detection with binomial significance + Otsu threshold."""
    edge_df = df.groupby([FROM_COL, TO_COL]).size().reset_index(name="edge_vol")
    G = nx.DiGraph()
    for _, r in edge_df.iterrows():
        G.add_edge(r[FROM_COL], r[TO_COL], weight=r["edge_vol"])

    p_multi = (edge_df["edge_vol"] >= 2).mean()
    renderers = df[TO_COL].unique()
    star_sig = {}
    multi_spoke_map = {}

    for ren in renderers:
        preds = list(G.predecessors(ren)) if ren in G else []
        k = len(preds)
        multi = set(ref for ref in preds if G[ref][ren]["weight"] >= 2)
        multi_spoke_map[ren] = multi
        n_multi = len(multi)
        if n_multi < 2 or k < 2:
            star_sig[ren] = 0.0
            continue
        p_val = max(1 - binom.cdf(n_multi - 1, k, p_multi), 1e-300)
        star_sig[ren] = -np.log10(p_val)

    all_scores = np.array([star_sig[r] for r in renderers])
    pos_scores = all_scores[all_scores > 0]
    threshold = _otsu_threshold(pos_scores) if len(pos_scores) >= 2 else 0
    star_hubs = set(r for r in renderers if star_sig[r] >= threshold)

    flagged_edges = set()
    for ren in star_hubs:
        for ref in multi_spoke_map[ren]:
            flagged_edges.add((ref, ren))

    edge_keys = list(zip(df[FROM_COL], df[TO_COL]))
    df["edge_vol"] = df.groupby([FROM_COL, TO_COL])["RecordID"].transform("count")
    df["HubSpokeAnomaly"] = np.array(
        [1 if k in flagged_edges else 0 for k in edge_keys])
    df["hub_label"] = np.where(df["HubSpokeAnomaly"] == 1, "Hub Anomaly", "")
    hub_provs = set(df.loc[df["HubSpokeAnomaly"] == 1, TO_COL].unique())
    return df, hub_provs


def detect_edge(df, contamination=0.06):
    """Isolation Forest Edge Rotation Detection."""
    SUST_EDGE_TH = 4  # Rule-based threshold for sustained-edge count

    edge_monthly = (
        df.groupby([FROM_COL, TO_COL, "YearMonth"])
        .agg(
            monthly_refs=("RecordID", "size"),
            monthly_charge=("ChargeAmount", "mean"),
            monthly_max_charge=("ChargeAmount", "max"),
            monthly_sum_charge=("ChargeAmount", "sum"),
        )
        .reset_index()
    )
    edge_agg = (
        edge_monthly.groupby([FROM_COL, TO_COL])
        .agg(
            n_months=("YearMonth", "nunique"),
            total_refs=("monthly_refs", "sum"),
            avg_monthly_refs=("monthly_refs", "mean"),
            std_monthly_refs=("monthly_refs", "std"),
            avg_charge=("monthly_charge", "mean"),
            max_charge=("monthly_max_charge", "max"),
            total_charge=("monthly_sum_charge", "sum"),
            first_month=("YearMonth", "min"),
            last_month=("YearMonth", "max"),
        )
        .reset_index()
    )
    edge_agg["std_monthly_refs"] = edge_agg["std_monthly_refs"].fillna(0)
    edge_agg["month_span"] = (edge_agg["last_month"] - edge_agg["first_month"]).apply(
        lambda x: x.n + 1 if hasattr(x, "n") else 1
    )
    edge_agg["activity_ratio"] = edge_agg["n_months"] / edge_agg["month_span"]
    edge_agg["is_sustained"] = (
        (edge_agg["n_months"] >= 3) & (edge_agg["total_refs"] >= 5)
    ).astype(int)

    charge_th = edge_agg["avg_charge"].median()
    edge_agg["is_charge_elevated"] = (
        (edge_agg["is_sustained"] == 1) & (edge_agg["avg_charge"] > charge_th)
    ).astype(int)

    data_max_month = df["YearMonth"].max()
    edge_agg["months_since_last"] = (
        data_max_month - edge_agg["last_month"]
    ).apply(lambda x: x.n if hasattr(x, "n") else 0)
    edge_agg["has_dropoff"] = (
        (edge_agg["is_sustained"] == 1) & (edge_agg["months_since_last"] >= 3)
    ).astype(int)

    prov_feats = (
        edge_agg.groupby(FROM_COL)
        .agg(
            n_targets=("n_months", "size"),
            n_sustained_edges=("is_sustained", "sum"),
            avg_edge_months=("n_months", "mean"),
            max_edge_months=("n_months", "max"),
            avg_total_refs=("total_refs", "mean"),
            max_total_refs=("total_refs", "max"),
            sum_total_refs=("total_refs", "sum"),
            avg_charge_across_edges=("avg_charge", "mean"),
            max_charge_across_edges=("max_charge", "max"),
            std_charge_across_edges=("avg_charge", "std"),
            total_charge=("total_charge", "sum"),
            avg_activity_ratio=("activity_ratio", "mean"),
        )
        .reset_index()
        .rename(columns={FROM_COL: "ProviderID"})
    )
    prov_feats["std_charge_across_edges"] = prov_feats["std_charge_across_edges"].fillna(0)
    prov_feats["sustained_ratio"] = (
        prov_feats["n_sustained_edges"] / prov_feats["n_targets"]
    )

    sust_charge = (
        edge_agg[edge_agg["is_sustained"] == 1]
        .groupby(FROM_COL)["avg_charge"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    sust_charge.columns = [FROM_COL, "sust_avg_charge", "sust_std_charge", "sust_count"]
    sust_charge["sust_std_charge"] = sust_charge["sust_std_charge"].fillna(0)
    prov_feats = prov_feats.merge(
        sust_charge.rename(columns={FROM_COL: "ProviderID"}), on="ProviderID", how="left"
    )
    prov_feats[["sust_avg_charge", "sust_std_charge", "sust_count"]] = prov_feats[
        ["sust_avg_charge", "sust_std_charge", "sust_count"]
    ].fillna(0)

    ce_count = (
        edge_agg[edge_agg["is_charge_elevated"] == 1]
        .groupby(FROM_COL)
        .size()
        .reset_index(name="n_charge_elevated")
    )
    drop_count = (
        edge_agg.groupby(FROM_COL)["has_dropoff"]
        .sum()
        .reset_index(name="n_dropoff_edges")
    )
    prov_feats = prov_feats.merge(
        ce_count.rename(columns={FROM_COL: "ProviderID"}), on="ProviderID", how="left"
    )
    prov_feats = prov_feats.merge(
        drop_count.rename(columns={FROM_COL: "ProviderID"}), on="ProviderID", how="left"
    )
    prov_feats["n_charge_elevated"] = prov_feats["n_charge_elevated"].fillna(0)
    prov_feats["n_dropoff_edges"] = prov_feats["n_dropoff_edges"].fillna(0)

    feat_cols = [
        "n_targets", "n_sustained_edges", "avg_edge_months", "max_edge_months",
        "avg_total_refs", "max_total_refs", "sum_total_refs",
        "avg_charge_across_edges", "max_charge_across_edges", "std_charge_across_edges",
        "total_charge", "avg_activity_ratio", "sustained_ratio",
        "sust_avg_charge", "sust_std_charge", "sust_count",
        "n_charge_elevated", "n_dropoff_edges",
    ]
    X = prov_feats[feat_cols].values
    provider_ids = prov_feats["ProviderID"].values

    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)

    # ── Signal 1: Isolation Forest ────────────────────────────────────────
    iso = IsolationForest(
        contamination=contamination, n_estimators=200, random_state=42, max_features=1.0
    )
    iso_preds = iso.fit_predict(X_scaled)
    flagged_if = set(provider_ids[iso_preds == -1])

    # ── Signal 2: Local Outlier Factor ────────────────────────────────────
    lof = LocalOutlierFactor(
        n_neighbors=min(20, max(5, len(X_scaled) // 4)),
        contamination=contamination, metric="euclidean"
    )
    lof_preds = lof.fit_predict(X_scaled)
    flagged_lof = set(provider_ids[lof_preds == -1])

    # ── Signal 3: Rule-Based Sustained-Edge Count ─────────────────────────
    prov_sustained_rule = (
        edge_agg.groupby(FROM_COL)["is_sustained"]
        .sum().reset_index(name="n_sustained_edges_rule")
    )
    flagged_rule = set(
        prov_sustained_rule[
            prov_sustained_rule["n_sustained_edges_rule"] >= SUST_EDGE_TH
        ][FROM_COL]
    )

    # ── Majority Vote (>=2 of 3 agree) ────────────────────────────────────
    flagged = set()
    for pid in provider_ids:
        votes = sum([
            pid in flagged_rule,
            pid in flagged_if,
            pid in flagged_lof,
        ])
        if votes >= 2:
            flagged.add(pid)

    # Map provider-level flags to record-level via sustained edges
    sust_from_flagged = edge_agg[
        (edge_agg[FROM_COL].isin(flagged)) & (edge_agg["is_sustained"] == 1)
    ]
    sustained_pairs = set(zip(sust_from_flagged[FROM_COL], sust_from_flagged[TO_COL]))
    edge_keys = list(zip(df[FROM_COL], df[TO_COL]))
    df["EdgeAnomalyFlag"] = np.array(
        [1 if k in sustained_pairs else 0 for k in edge_keys]
    )
    df["edge_label"] = np.where(df["EdgeAnomalyFlag"] == 1, "Edge Anomaly", "")
    return df, flagged


def build_ml_output(row):
    labels = []
    if row["loop_label"]:
        labels.append(row["loop_label"])
    if row["financial_label"]:
        labels.append(row["financial_label"])
    if row["hub_label"]:
        labels.append(row["hub_label"])
    if row["edge_label"]:
        labels.append(row["edge_label"])
    return ", ".join(labels) if labels else "Normal"


# ═══════════════════════════════════════════════════════════════════════════════
# CHART HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def plot_cm(y_true, y_pred, title="", accent="#e74c3c"):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    # Fixed colors per cell meaning (not driven by value)
    #   TN = pale green (correct),  FP = pale red (error)
    #   FN = pale red (error),      TP = pale green (correct)
    cell_colors = [["#d5f5e3", "#f5b7b1"],   # TN pale green,  FP pale red
                   ["#f5b7b1", "#d5f5e3"]]   # FN pale red,    TP pale green

    labels_text = [["TN", "FP"], ["FN", "TP"]]
    z = [[tn, fp], [fn, tp]]
    text = [[f"{labels_text[i][j]}<br><b>{z[i][j]:,}</b>" for j in range(2)] for i in range(2)]

    fig = go.Figure()

    # Draw each cell as a separate shape + annotation (fixed color per meaning)
    for i in range(2):
        for j in range(2):
            fig.add_shape(
                type="rect",
                x0=j - 0.5, x1=j + 0.5,
                y0=i - 0.5, y1=i + 0.5,
                fillcolor=cell_colors[i][j],
                line=dict(color="white", width=2),
                layer="below",
            )
            fig.add_annotation(
                x=j, y=i,
                text=f"<b>{labels_text[i][j]}</b><br>{z[i][j]:,}",
                showarrow=False,
                font=dict(size=15, color="#2c3e50"),
            )

    fig.update_xaxes(
        tickvals=[0, 1], ticktext=["Pred Normal", "Pred Anomaly"],
        range=[-0.5, 1.5], side="bottom",
        showgrid=False, zeroline=False, fixedrange=True,
    )
    fig.update_yaxes(
        tickvals=[0, 1], ticktext=["Actual Normal", "Actual Anomaly"],
        range=[1.5, -0.5],  # reversed so row 0 = top
        showgrid=False, zeroline=False, fixedrange=True,
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=13)),
        height=280,
        margin=dict(l=10, r=10, t=35, b=10),
        plot_bgcolor="white",
        dragmode=False,
    )
    # Remove all toolbar buttons (zoom, pan, reset, etc.)
    fig.update_layout(modebar=dict(remove=[
        "zoom2d", "pan2d", "select2d", "lasso2d", "zoomIn2d", "zoomOut2d",
        "autoScale2d", "resetScale2d", "toImage",
    ]))
    return fig


def plot_gauge(value, title, color):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value * 100,
            title={"text": title, "font": {"size": 13}},
            number={"suffix": "%", "font": {"size": 22}},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%"},
                "bar": {"color": color},
                "bgcolor": "lightgray",
                "steps": [
                    {"range": [0, 50], "color": "#f8d7da"},
                    {"range": [50, 80], "color": "#fff3cd"},
                    {"range": [80, 100], "color": "#d4edda"},
                ],
            },
        )
    )
    fig.update_layout(height=180, margin=dict(l=15, r=15, t=35, b=5))
    return fig


def metrics_from(y_true, y_pred):
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return prec, rec, acc, tn, fp, fn, tp


# ═══════════════════════════════════════════════════════════════════════════════
# GRAPH BUILDER (pyvis / fallback)
# ═══════════════════════════════════════════════════════════════════════════════

def build_graph_html(df, filter_type="All Anomalies", max_nodes=500, physics_mode="Physics"):
    """Build an interactive HTML graph using pyvis (or plotly fallback).
    physics_mode: 'Physics' = auto-layout with physics, 'Normal' = static/draggable.
    """

    # Determine per-node anomaly types
    node_types = {}
    for col_flag, anom_name in [
        ("LoopAnomaly", "Loop"),
        ("flag_financial", "Financial"),
        ("HubSpokeAnomaly", "Hub"),
        ("EdgeAnomalyFlag", "Edge"),
    ]:
        if col_flag not in df.columns:
            continue
        flagged = df[df[col_flag] == 1]
        for prov_col in [FROM_COL, TO_COL]:
            for prov in flagged[prov_col].unique():
                node_types.setdefault(prov, set()).add(anom_name)

    # Filter edges
    if filter_type == "Loop":
        edf = df[df["LoopAnomaly"] == 1]
    elif filter_type == "Financial":
        edf = df[df["flag_financial"] == 1]
    elif filter_type == "Hub":
        edf = df[df["HubSpokeAnomaly"] == 1]
    elif filter_type == "Edge":
        edf = df[df["EdgeAnomalyFlag"] == 1]
    elif filter_type == "All Anomalies":
        edf = df[
            (df["LoopAnomaly"] == 1)
            | (df["flag_financial"] == 1)
            | (df["HubSpokeAnomaly"] == 1)
            | (df["EdgeAnomalyFlag"] == 1)
        ]
    else:
        edf = df

    edge_weights = edf.groupby([FROM_COL, TO_COL]).size().reset_index(name="weight")

    # Determine edge anomaly type for coloring
    def edge_color_for(row):
        sub = edf[(edf[FROM_COL] == row[FROM_COL]) & (edf[TO_COL] == row[TO_COL])]
        if "LoopAnomaly" in sub.columns and sub["LoopAnomaly"].any():
            return COLOR_LOOP
        if "EdgeAnomalyFlag" in sub.columns and sub["EdgeAnomalyFlag"].any():
            return COLOR_EDGE
        if "HubSpokeAnomaly" in sub.columns and sub["HubSpokeAnomaly"].any():
            return COLOR_HUB
        if "flag_financial" in sub.columns and sub["flag_financial"].any():
            return COLOR_FIN
        return "#7f8c8d"

    COLOR_MAP = {
        "Loop": COLOR_LOOP,
        "Financial": COLOR_FIN,
        "Hub": COLOR_HUB,
        "Edge": COLOR_EDGE,
    }

    # Limit nodes for performance
    all_nodes = set(edge_weights[FROM_COL]) | set(edge_weights[TO_COL])
    if len(all_nodes) > max_nodes:
        top_edges = edge_weights.nlargest(max_nodes, "weight")
        edge_weights = top_edges
        all_nodes = set(edge_weights[FROM_COL]) | set(edge_weights[TO_COL])

    n_nodes = len(all_nodes)
    n_edges = len(edge_weights)

    if not PYVIS_AVAILABLE or n_nodes == 0:
        return _plotly_graph_fallback(edge_weights, node_types, COLOR_MAP, n_nodes, n_edges)

    # ── pyvis graph ──
    net = Network(
        height="700px",
        width="100%",
        directed=True,
        bgcolor="#1a1a2e",
        font_color="white",
        select_menu=False,
        filter_menu=False,
    )
    # Both modes start with same physics layout engine
    net.barnes_hut(
        gravity=-30000,
        central_gravity=0.3,
        spring_length=200,
        spring_strength=0.001,
        damping=0.09,
        overlap=0,
    )
    net.toggle_physics(True)

    # Nodes
    for p in all_nodes:
        types = node_types.get(p, set())
        if len(types) > 1:
            color = COLOR_MULTI
        elif len(types) == 1:
            color = COLOR_MAP.get(list(types)[0], COLOR_NORMAL)
        else:
            color = COLOR_NORMAL
        n_recs = len(df[(df[FROM_COL] == p) | (df[TO_COL] == p)])
        size = min(8 + n_recs * 0.3, 40)
        title_html = (
            f"<b>{p}</b><br>"
            f"Types: {', '.join(sorted(types)) if types else 'Normal'}<br>"
            f"Records: {n_recs}"
        )
        net.add_node(
            p,
            label=p,
            color=color,
            size=size,
            title=title_html,
            borderWidth=2,
            borderWidthSelected=4,
        )

    # Edges
    for _, row in edge_weights.iterrows():
        w = row["weight"]
        width = min(1 + w * 0.3, 8)
        ec = edge_color_for(row)
        title_text = f"{row[FROM_COL]} \u2192 {row[TO_COL]}: {w} records"
        net.add_edge(
            row[FROM_COL],
            row[TO_COL],
            value=w,
            width=width,
            color=ec,
            title=title_text,
            arrows="to",
            smooth={"type": "curvedCW", "roundness": 0.1},
        )

    # Save to temp and read HTML
    tmp = tempfile.NamedTemporaryFile(
        delete=False, suffix=".html", mode="w", encoding="utf-8"
    )
    net.save_graph(tmp.name)
    tmp.close()
    with open(tmp.name, "r", encoding="utf-8") as f:
        html = f.read()
    os.unlink(tmp.name)

    # For Normal mode: inject JS to freeze physics after layout stabilizes
    if physics_mode == "Normal":
        stabilize_js = """
        <script type="text/javascript">
        // Wait for vis.js network to be ready, then freeze after stabilization
        (function freezeAfterStabilize() {
            function attach() {
                if (typeof network === 'undefined') {
                    setTimeout(attach, 200);
                    return;
                }
                // Listen for stabilization complete
                network.on('stabilizationIterationsDone', function() {
                    network.setOptions({ physics: { enabled: false } });
                    network.fit();
                });
                // Also set a safety timeout — if stabilizationIterationsDone
                // never fires (e.g., very small graph), freeze after 5 seconds
                setTimeout(function() {
                    try {
                        network.setOptions({ physics: { enabled: false } });
                        network.fit();
                    } catch(e) {}
                }, 5000);
            }
            attach();
        })();
        </script>
        </body>
        """
        html = html.replace("</body>", stabilize_js)

    return html, n_nodes, n_edges


def _plotly_graph_fallback(edge_weights, node_types, color_map, n_nodes, n_edges):
    """Fallback network using plotly when pyvis is not available."""
    G_tmp = nx.DiGraph()
    for _, row in edge_weights.iterrows():
        G_tmp.add_edge(row[FROM_COL], row[TO_COL], weight=row["weight"])
    if len(G_tmp) == 0:
        return "<p style='color:white'>No edges to display.</p>", 0, 0
    pos = nx.spring_layout(G_tmp, k=1.5, iterations=50, seed=42)

    edge_x, edge_y = [], []
    for u, v in G_tmp.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y, mode="lines",
        line=dict(width=0.8, color="#888"), hoverinfo="none",
    )
    node_x = [pos[n][0] for n in G_tmp.nodes()]
    node_y = [pos[n][1] for n in G_tmp.nodes()]
    node_colors = []
    for n in G_tmp.nodes():
        types = node_types.get(n, set())
        if len(types) > 1:
            node_colors.append(COLOR_MULTI)
        elif len(types) == 1:
            node_colors.append(color_map.get(list(types)[0], COLOR_NORMAL))
        else:
            node_colors.append(COLOR_NORMAL)
    node_trace = go.Scatter(
        x=node_x, y=node_y, mode="markers+text",
        marker=dict(size=10, color=node_colors, line_width=1),
        text=list(G_tmp.nodes()), textposition="top center",
        textfont=dict(size=8), hoverinfo="text",
    )
    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        showlegend=False, height=700,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor="#1a1a2e", paper_bgcolor="#1a1a2e",
        font_color="white", margin=dict(l=0, r=0, t=0, b=0),
    )
    html = fig.to_html(include_plotlyjs="cdn", full_html=True)
    return html, n_nodes, n_edges


# ═══════════════════════════════════════════════════════════════════════════════
# ANOMALY BLOCK RENDERER
# ═══════════════════════════════════════════════════════════════════════════════

# Global counter to ensure unique keys for plotly charts
_chart_counter = {"n": 0}

def _next_key(prefix="chart"):
    _chart_counter["n"] += 1
    return f"{prefix}_{_chart_counter['n']}"


def render_anomaly_block(
    title, icon, y_true, y_pred,
    accent_color, extra_chart_fn=None, block_id="block",
):
    """Render one anomaly detection block with metrics, CM, gauges, and extra chart."""
    prec, rec, acc, tn, fp, fn, tp = metrics_from(y_true, y_pred)

    st.markdown(f"### {icon} {title}")

    # Metric cards row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Precision", f"{prec * 100:.2f}%")
    m2.metric("Recall", f"{rec * 100:.2f}%")
    m3.metric("Accuracy", f"{acc * 100:.2f}%")
    m4.metric("TP / FP / FN", f"{tp} / {fp} / {fn}")

    # Charts row
    g1, g2, g3 = st.columns([1.2, 1, 1.2])
    with g1:
        st.plotly_chart(
            plot_cm(y_true, y_pred, "Confusion Matrix", accent_color),
            use_container_width=True,
            key=f"cm_{block_id}",
            config={"staticPlot": True},
        )
    with g2:
        st.plotly_chart(plot_gauge(prec, "Precision", accent_color), use_container_width=True, key=f"prec_gauge_{block_id}")
        st.plotly_chart(plot_gauge(rec, "Recall", "#3498db"), use_container_width=True, key=f"rec_gauge_{block_id}")
    with g3:
        if extra_chart_fn:
            fig = extra_chart_fn()
            if fig is not None:
                st.plotly_chart(fig, use_container_width=True, key=f"extra_{block_id}")

    return prec, rec, acc


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN APP
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    st.markdown("# \U0001F50D IntegritIQ \u2014 Kickback Anomaly Detection Dashboard")
    st.caption(
        "Upload a claims Excel file \u2192 Run all 4 anomaly detectors "
        "\u2192 View analytics, interactive graph, and filterable data"
    )

    # ── Sidebar ──────────────────────────────────────────────────────────────
    # Fixed detection parameters (production defaults)
    min_edge_recs = 20
    contamination = 0.06

    with st.sidebar:
        st.markdown("### \U0001F4C1 Data Upload")
        uploaded = st.file_uploader("Upload Claims Excel", type=["xlsx", "xls"])

    if not uploaded:
        st.info(
            "\U0001F448 Upload an Excel file from the sidebar to get started.  \n"
            "The file should contain columns: ReferringProviderID, RenderingProviderID, "
            "ChargeAmount, AllowedAmount, ServiceType, ClaimDate, and optionally Outcome."
        )
        return

    # ── Load + Detect ────────────────────────────────────────────────────────
    file_bytes = uploaded.read()

    with st.spinner("Loading data and running all 4 detectors\u2026"):
        raw_df, df = load_data(file_bytes)
        df, G, edge_to_recs, cycle_meta = detect_loops(df, min_edge_recs)
        df = detect_financial(df)
        df, hub_provs = detect_hub(df)
        df, flagged_provs = detect_edge(df, contamination)
        df["ML_Output"] = df.apply(build_ml_output, axis=1)

        # ── Auto-save output Excel ──────────────────────────────────────────
        src_name = os.path.splitext(uploaded.name)[0]
        out_name = f"{src_name}_Output.xlsx"
        out_path = os.path.join(os.getcwd(), out_name)
        df.to_excel(out_path, index=False, engine="openpyxl")
        st.success(f"Saved: **{out_name}**  ({len(df):,} rows)")

    has_pattern_type = "PatternType" in df.columns
    has_outcome = "Outcome" in df.columns

    # ── Build PatternType-based ground-truth columns ─────────────────────────
    if has_pattern_type:
        # Loop GT: PatternType starts with "Loop_" or "Recip_"
        df["GT_Loop"] = df["PatternType"].apply(
            lambda x: 1 if (str(x).startswith("Loop_") or str(x).startswith("Recip_")) else 0
        )
        # Hub GT: PatternType starts with "Hub_"
        df["GT_Hub"] = df["PatternType"].apply(
            lambda x: 1 if str(x).startswith("Hub_") else 0
        )
        # Edge GT: PatternType starts with "Edge_"
        df["GT_Edge"] = df["PatternType"].apply(
            lambda x: 1 if str(x).startswith("Edge_") else 0
        )
        # Financial GT: check if PatternType has Financial patterns;
        # if not, fall back to Outcome column
        if df["PatternType"].astype(str).str.startswith("Financial").any():
            df["GT_Financial"] = df["PatternType"].apply(
                lambda x: 1 if str(x).startswith("Financial") else 0
            )
        elif has_outcome:
            df["GT_Financial"] = (df["Outcome"] == "Financial_Anomaly").astype(int)
        else:
            df["GT_Financial"] = 0

    has_ground_truth = has_pattern_type

    # ── Overview ─────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("## \U0001F4CA Dataset Overview")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Records", f"{len(df):,}")
    c2.metric("Unique Referring", f"{df[FROM_COL].nunique():,}")
    c3.metric("Unique Rendering", f"{df[TO_COL].nunique():,}")
    c4.metric("Graph Nodes", f"{G.number_of_nodes():,}")
    c5.metric("Graph Edges", f"{G.number_of_edges():,}")

    if has_ground_truth:
        col_a, col_b = st.columns(2)
        with col_a:
            pt = df["PatternType"].value_counts()
            fig_pt = px.pie(
                values=pt.values, names=pt.index,
                title="Ground Truth (PatternType)", hole=0.4,
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            fig_pt.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_pt, use_container_width=True, key="pie_patterntype")
        with col_b:
            ml = df["ML_Output"].value_counts()
            fig_ml = px.pie(
                values=ml.values, names=ml.index,
                title="Detected (ML_Output)", hole=0.4,
                color_discrete_sequence=px.colors.qualitative.Pastel,
            )
            fig_ml.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_ml, use_container_width=True, key="pie_mloutput")

    # ── Anomaly Detection Blocks ─────────────────────────────────────────────
    st.markdown("---")
    st.markdown("## \U0001F3AF Anomaly Detection Results")

    if not has_ground_truth:
        st.warning(
            "No **PatternType** column found \u2014 confusion matrices and metrics "
            "require ground-truth labels. Showing detection counts only."
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Loop Flagged", f"{df['LoopAnomaly'].sum():,}")
        m2.metric("Financial Flagged", f"{df['flag_financial'].sum():,}")
        m3.metric("Hub Flagged", f"{df['HubSpokeAnomaly'].sum():,}")
        m4.metric("Edge Flagged", f"{df['EdgeAnomalyFlag'].sum():,}")
    else:
        # ── BLOCK 1: LOOP ────────────────────────────────────────────────────
        with st.expander(
            "\U0001F504 **Loop / Triad / Reciprocal** \u2014 Graph + SCC + Cycles",
            expanded=True,
        ):
            y_true_loop = df["GT_Loop"].values
            y_pred_loop = df["LoopAnomaly"].values

            def loop_extra():
                loop_df = df[df["LoopAnomaly"] == 1]
                if len(loop_df) == 0:
                    return None
                sd = loop_df["LoopSize"].value_counts().sort_index()
                fig = px.bar(
                    x=[f"Size {s}" for s in sd.index], y=sd.values,
                    title="Detected Cycles by Size",
                    labels={"x": "Cycle Size", "y": "Records"},
                    color=sd.values, color_continuous_scale="Reds",
                )
                fig.update_layout(
                    height=400, margin=dict(l=10, r=10, t=40, b=10), showlegend=False
                )
                return fig

            render_anomaly_block(
                "Loop / Triad / Reciprocal Detection",
                "\U0001F504", y_true_loop, y_pred_loop,
                COLOR_LOOP, loop_extra, block_id="loop",
            )
            st.info(
                f"Distinct cycles found: **{len(cycle_meta)}** | "
                f"Flagged records: **{df['LoopAnomaly'].sum():,}**"
            )

        # ── BLOCK 2: FINANCIAL ───────────────────────────────────────────────
        with st.expander(
            "\U0001F4B0 **Financial Anomaly** \u2014 IQR per ServiceType", expanded=True
        ):
            y_true_fin = df["GT_Financial"].values
            y_pred_fin = df["flag_financial"].values

            def fin_extra():
                fig = px.box(
                    df, x="ServiceType", y="charge_allowed_ratio",
                    color=df["flag_financial"].map({0: "Normal", 1: "Flagged"}),
                    title="Charge / Allowed Ratio by ServiceType",
                    labels={"charge_allowed_ratio": "Ratio", "color": "Status"},
                )
                fig.update_layout(
                    height=400, margin=dict(l=10, r=10, t=40, b=10)
                )
                return fig

            render_anomaly_block(
                "Financial Anomaly Detection",
                "\U0001F4B0", y_true_fin, y_pred_fin,
                COLOR_FIN, fin_extra, block_id="fin",
            )
            st.info(
                f"Flagged records: **{df['flag_financial'].sum():,}** | "
                f"Service types: **{df['ServiceType'].nunique()}**"
            )

        # ── BLOCK 3: HUB ────────────────────────────────────────────────────
        with st.expander(
            "\U0001F578\uFE0F **Hub-and-Spoke** \u2014 Binomial Significance + Otsu Auto-Threshold", expanded=True
        ):
            y_true_hub = df["GT_Hub"].values
            y_pred_hub = df["HubSpokeAnomaly"].values

            def hub_extra():
                hdf = df[df["HubSpokeAnomaly"] == 1]
                if len(hdf) == 0:
                    return None
                spokes = (
                    hdf.groupby(TO_COL)[FROM_COL].nunique()
                    .reset_index(name="Spokes")
                    .sort_values("Spokes", ascending=False)
                    .head(15)
                )
                fig = px.bar(
                    spokes, x=TO_COL, y="Spokes",
                    title="Hub Providers \u2014 Unique Spokes",
                    color="Spokes", color_continuous_scale="Purples",
                )
                fig.update_layout(
                    height=400, margin=dict(l=10, r=10, t=40, b=10), showlegend=False
                )
                return fig

            render_anomaly_block(
                "Hub-and-Spoke Detection",
                "\U0001F578\uFE0F", y_true_hub, y_pred_hub,
                COLOR_HUB, hub_extra, block_id="hub",
            )
            st.info(
                f"Hub providers: **{len(hub_provs)}** | "
                f"Flagged records: **{df['HubSpokeAnomaly'].sum():,}**"
            )

        # ── BLOCK 4: EDGE ───────────────────────────────────────────────────
        with st.expander(
            "\U0001F500 **Edge Rotation** \u2014 Isolation Forest (Unsupervised ML)", expanded=True
        ):
            y_true_edge = df["GT_Edge"].values
            y_pred_edge = df["EdgeAnomalyFlag"].values

            def edge_extra():
                edf = df[df["EdgeAnomalyFlag"] == 1]
                if len(edf) == 0:
                    return None
                pc = (
                    edf[FROM_COL].value_counts().head(15)
                    .reset_index()
                )
                pc.columns = ["Provider", "Records"]
                fig = px.bar(
                    pc, x="Provider", y="Records",
                    title="Top Flagged Rotation Providers",
                    color="Records", color_continuous_scale="Greens",
                )
                fig.update_layout(
                    height=400, margin=dict(l=10, r=10, t=40, b=10), showlegend=False
                )
                return fig

            render_anomaly_block(
                "Edge Rotation Detection",
                "\U0001F500", y_true_edge, y_pred_edge,
                COLOR_EDGE, edge_extra, block_id="edge",
            )
            st.info(
                f"Flagged providers (Isolation Forest): **{len(flagged_provs)}** | "
                f"Flagged records: **{df['EdgeAnomalyFlag'].sum():,}**"
            )

        # (Side-by-Side Comparison block removed)

    # ═════════════════════════════════════════════════════════════════════════
    # INTERACTIVE GRAPH VIEWER
    # ═════════════════════════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown("## \U0001F310 Interactive Referral Graph")
    st.caption(
        "Zoom with scroll wheel \u00B7 Drag to pan \u00B7 "
        "Click nodes to highlight \u00B7 Physics auto-layout"
    )

    gc1, gc2 = st.columns([1, 5])
    with gc1:
        graph_filter = st.radio(
            "Show:",
            ["All Anomalies", "Loop", "Financial", "Hub", "Edge", "Everything"],
            index=0,
        )
        st.markdown("---")
        physics_mode = st.radio(
            "Interaction Mode:",
            ["Physics", "Normal"],
            index=0,
            help="**Physics**: auto-layout with bouncy simulation. "
                 "**Normal**: static graph, drag nodes freely without bouncing.",
        )
        max_nodes = st.slider("Max Nodes", 50, 1000, 500, 50)
        st.markdown("---")
        st.markdown("**Legend**")
        st.markdown(
            f'<span class="legend-dot" style="background:{COLOR_LOOP}"></span> Loop &nbsp;&nbsp;'
            f'<span class="legend-dot" style="background:{COLOR_FIN}"></span> Financial<br>'
            f'<span class="legend-dot" style="background:{COLOR_HUB}"></span> Hub &nbsp;&nbsp;'
            f'<span class="legend-dot" style="background:{COLOR_EDGE}"></span> Edge<br>'
            f'<span class="legend-dot" style="background:{COLOR_NORMAL}"></span> Normal &nbsp;&nbsp;'
            f'<span class="legend-dot" style="background:{COLOR_MULTI}"></span> Multiple',
            unsafe_allow_html=True,
        )
    with gc2:
        with st.spinner("Building graph\u2026"):
            html_content, n_n, n_e = build_graph_html(df, graph_filter, max_nodes, physics_mode)
        st.caption(f"Showing **{n_n}** nodes, **{n_e}** edges")
        components.html(html_content, height=720, scrolling=True)

    # ═════════════════════════════════════════════════════════════════════════
    # DATA EXPLORER — Column-header dropdown filters (Excel-style)
    # ═════════════════════════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown("## \U0001F4CB Data Explorer")

    # Columns to show (hide internal flags)
    hide = {
        "RecordID", "LoopAnomaly", "LoopSize", "flag_financial",
        "HubSpokeAnomaly", "EdgeAnomalyFlag", "charge_allowed_ratio",
        "edge_vol", "YearMonth",
        "loop_label", "financial_label", "hub_label", "edge_label",
        "is_hub_prov",
        "GT_Loop", "GT_Financial", "GT_Hub", "GT_Edge",
    }
    show_cols = [c for c in df.columns if c not in hide]
    display = df[show_cols].copy()

    # ── Column-header filter buttons ─────────────────────────────────────
    st.markdown(
        "Click any **column header** below to open its filter. "
        "Select the values you want to keep."
    )

    COLS_PER_ROW = 5
    for row_start in range(0, len(show_cols), COLS_PER_ROW):
        batch = show_cols[row_start : row_start + COLS_PER_ROW]
        ui_cols = st.columns(len(batch))
        for j, col_name in enumerate(batch):
            with ui_cols[j]:
                fkey = f"flt_{col_name}"
                active = st.session_state.get(fkey, [])
                marker = f" \u2714 {len(active)}" if active else ""
                with st.popover(
                    f"\u25BC {col_name}{marker}", use_container_width=True
                ):
                    # Unique values as strings for reliable comparison
                    raw_unique = display[col_name].dropna().unique()
                    try:
                        sorted_unique = sorted(raw_unique)
                    except TypeError:
                        sorted_unique = sorted(raw_unique, key=str)
                    str_unique = [str(v) for v in sorted_unique]

                    st.multiselect(
                        "Select values to keep:",
                        options=str_unique,
                        key=fkey,
                    )

    # ── Gather active filters & apply ────────────────────────────────────
    active_filters = {}
    for col_name in show_cols:
        vals = st.session_state.get(f"flt_{col_name}", [])
        if vals:
            active_filters[col_name] = vals

    filtered = display.copy()
    for col_name, sel_vals in active_filters.items():
        filtered = filtered[filtered[col_name].astype(str).isin(sel_vals)]

    # ── Status bar + Clear All ───────────────────────────────────────────
    n_active = len(active_filters)
    if n_active > 0:
        c_info, c_btn = st.columns([4, 1])
        with c_info:
            filter_tags = ", ".join(
                f"**{c}** ({len(v)})" for c, v in active_filters.items()
            )
            st.info(
                f"Showing **{len(filtered):,}** of {len(display):,} records "
                f"\u00B7 Filters: {filter_tags}"
            )
        with c_btn:
            if st.button("\u274C Clear All"):
                for cn in show_cols:
                    fk = f"flt_{cn}"
                    if fk in st.session_state:
                        del st.session_state[fk]
                st.rerun()
    else:
        st.markdown(
            f"**{len(display):,}** records \u00B7 **{len(show_cols)}** columns"
        )

    # ── Data table ───────────────────────────────────────────────────────
    st.dataframe(
        filtered,
        height=700,
        use_container_width=True,
        column_config={
            "ChargeAmount": st.column_config.NumberColumn(format="$%.2f"),
            "AllowedAmount": st.column_config.NumberColumn(format="$%.2f"),
            "PaidAmount": st.column_config.NumberColumn(format="$%.2f"),
            "ClaimDate": st.column_config.DateColumn(format="YYYY-MM-DD"),
        },
    )

    # ── Download (filtered data) ─────────────────────────────────────────
    @st.cache_data
    def to_csv(dataframe):
        return dataframe.to_csv(index=False).encode("utf-8")

    st.download_button(
        "\U0001F4E5 Download Filtered Data (CSV)",
        to_csv(filtered),
        "kickback_data_filtered.csv",
        "text/csv",
    )


if __name__ == "__main__":
    main()
