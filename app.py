"""
AdSpend Guardian
================
An ad fraud & traffic anomaly detection dashboard modeled on internal
Trust & Safety / Ad Quality tooling used at large ad platforms.

This build runs 100% OFFLINE — no API keys, no paid cloud services.
- Anomaly detection: scikit-learn Isolation Forest (local, unsupervised)
- Investigation reports: a local rule-based / template narrative engine
  (deterministic "NLG" — reads the numeric findings and writes English
  sentences from them; never makes the fraud determination itself)

Author: Muhammad Ibrar
"""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------
# PAGE CONFIG + THEME
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="AdSpend Guardian",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DARK_BG = "#07090f"
PANEL_BG = "#0d1119"
NEON_CYAN = "#00f6ff"
NEON_GREEN = "#39ff88"
NEON_RED = "#ff3b5c"
NEON_AMBER = "#ffb347"
MUTED = "#7a8494"

CUSTOM_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;700&family=Inter:wght@400;600;800&display=swap');

html, body, [class*="css"]  {{
    font-family: 'Inter', sans-serif;
}}

.stApp {{
    background: radial-gradient(circle at 20% 0%, #0b1120 0%, {DARK_BG} 55%);
    color: #d7e2ee;
}}

section[data-testid="stSidebar"] {{
    background: {PANEL_BG};
    border-right: 1px solid rgba(0,246,255,0.15);
}}

h1, h2, h3 {{
    font-family: 'Inter', sans-serif;
    font-weight: 800;
    letter-spacing: 0.02em;
}}

h1 {{
    color: {NEON_CYAN};
    text-shadow: 0 0 18px rgba(0,246,255,0.35);
}}

/* Data tables / numeric text in JetBrains Mono */
.stDataFrame, .stTable, code, pre {{
    font-family: 'JetBrains Mono', monospace !important;
}}

div[data-testid="stMetricValue"] {{
    font-family: 'JetBrains Mono', monospace;
    color: {NEON_GREEN};
    text-shadow: 0 0 12px rgba(57,255,136,0.35);
}}

div[data-testid="stMetricLabel"] {{
    color: {MUTED};
    text-transform: uppercase;
    font-size: 0.75rem;
    letter-spacing: 0.08em;
}}

.stTabs [data-baseweb="tab-list"] {{
    gap: 4px;
    border-bottom: 1px solid rgba(0,246,255,0.15);
}}

.stTabs [data-baseweb="tab"] {{
    background: {PANEL_BG};
    border-radius: 6px 6px 0 0;
    color: {MUTED};
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.85rem;
}}

.stTabs [aria-selected="true"] {{
    color: {NEON_CYAN} !important;
    background: #101828 !important;
    border-bottom: 2px solid {NEON_CYAN};
}}

.risk-badge {{
    display: inline-block;
    padding: 3px 10px;
    border-radius: 4px;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    font-size: 0.78rem;
    letter-spacing: 0.05em;
}}

.badge-low {{ background: rgba(57,255,136,0.12); color: {NEON_GREEN}; border: 1px solid {NEON_GREEN}; }}
.badge-medium {{ background: rgba(255,179,71,0.12); color: {NEON_AMBER}; border: 1px solid {NEON_AMBER}; }}
.badge-high {{ background: rgba(255,111,60,0.12); color: #ff6f3c; border: 1px solid #ff6f3c; }}
.badge-critical {{ background: rgba(255,59,92,0.15); color: {NEON_RED}; border: 1px solid {NEON_RED}; }}

.report-box {{
    background: {PANEL_BG};
    border: 1px solid rgba(0,246,255,0.2);
    border-left: 3px solid {NEON_CYAN};
    border-radius: 6px;
    padding: 18px 22px;
    font-family: 'Inter', sans-serif;
    line-height: 1.65;
    color: #cfe3ee;
}}

.offline-pill {{
    display: inline-block;
    background: rgba(57,255,136,0.1);
    color: {NEON_GREEN};
    border: 1px solid {NEON_GREEN};
    border-radius: 999px;
    padding: 2px 12px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.06em;
}}

hr {{
    border-color: rgba(255,255,255,0.08);
}}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

FEATURE_COLS = [
    "click_through_rate",
    "conversion_rate",
    "avg_session_duration",
    "click_timing_variance",
    "ip_diversity_ratio",
]

# --------------------------------------------------------------------------
# 1. SYNTHETIC DATA GENERATION
# --------------------------------------------------------------------------
def generate_traffic_data(n_sources: int = 16, anomaly_ratio: float = 0.25, seed: int | None = None) -> pd.DataFrame:
    """
    Generate a synthetic ad-traffic dataset with one row per traffic source.

    Columns:
        traffic_source, clicks, impressions, conversions,
        avg_session_duration, click_timing_variance, ip_diversity_ratio,
        device_type, spend

    A configurable share of sources are seeded with fraud-like signatures
    (very high CTR, near-zero session duration, low IP diversity, tightly
    clustered click timing) so the detector has something real to catch.
    """
    rng = np.random.default_rng(seed)

    source_pool = [
        "Google Search Network", "Meta Audience Network", "TikTok Ads",
        "Programmatic DSP - TradeDesk", "Snapchat Ads", "Reddit Ads",
        "Affiliate Network - AdX Partners", "Native Ad Exchange - Taboola",
        "Native Ad Exchange - Outbrain", "In-App Rewarded Video Network",
        "Push Notification Network", "Pop-Under Traffic Broker",
        "Bing Search Ads", "Pinterest Ads", "LinkedIn Sponsored Content",
        "Regional Ad Network - APAC", "Regional Ad Network - LATAM",
        "Influencer Referral Links", "Browser Extension Ad Network",
        "Incentivized Survey Traffic",
    ]
    n_sources = min(n_sources, len(source_pool))
    chosen_sources = list(rng.choice(source_pool, size=n_sources, replace=False))

    n_anomalous = max(1, int(round(n_sources * anomaly_ratio))) if n_sources > 1 else 0
    anomalous_idx = set(rng.choice(n_sources, size=n_anomalous, replace=False)) if n_anomalous else set()

    device_types = ["Mobile", "Desktop", "Tablet", "CTV"]
    rows = []

    for i, source in enumerate(chosen_sources):
        is_anomalous = i in anomalous_idx

        impressions = int(rng.integers(20_000, 400_000))

        if is_anomalous:
            # Fraud-shaped signature: inflated clicks, low quality signals
            ctr_raw = rng.uniform(0.18, 0.45)          # abnormally high CTR
            clicks = int(impressions * ctr_raw)
            conv_rate = rng.uniform(0.0005, 0.01)        # clicks rarely convert
            avg_session = rng.uniform(1.0, 6.0)          # bounce-like sessions (seconds)
            timing_variance = rng.uniform(0.02, 0.4)     # bot-like, clustered click timing
            ip_diversity = rng.uniform(0.02, 0.18)       # few unique IPs -> click farm / proxy pool
            cpc = rng.uniform(0.15, 0.9)
        else:
            ctr_raw = rng.uniform(0.01, 0.06)
            clicks = int(impressions * ctr_raw)
            conv_rate = rng.uniform(0.02, 0.09)
            avg_session = rng.uniform(35, 240)
            timing_variance = rng.uniform(0.55, 0.95)
            ip_diversity = rng.uniform(0.55, 0.97)
            cpc = rng.uniform(0.4, 2.5)

        conversions = max(0, int(clicks * conv_rate))
        spend = round(clicks * cpc, 2)

        rows.append({
            "traffic_source": source,
            "clicks": clicks,
            "impressions": impressions,
            "conversions": conversions,
            "avg_session_duration": round(avg_session, 2),
            "click_timing_variance": round(timing_variance, 4),
            "ip_diversity_ratio": round(ip_diversity, 4),
            "device_type": rng.choice(device_types),
            "spend": spend,
            "_seeded_anomalous": is_anomalous,  # ground-truth flag, demo/debug only
        })

    df = pd.DataFrame(rows)
    df["click_through_rate"] = (df["clicks"] / df["impressions"]).round(4)
    df["conversion_rate"] = (df["conversions"] / df["clicks"].replace(0, np.nan)).fillna(0).round(4)
    return df


# --------------------------------------------------------------------------
# 2. ISOLATION FOREST TRAINING
# --------------------------------------------------------------------------
def train_anomaly_model(df: pd.DataFrame, contamination: float = 0.25, seed: int = 42):
    """
    Train a scikit-learn Isolation Forest on standardized traffic-source
    features. Returns (model, scaler, feature_matrix).

    Edge case: with very few sources (<=2), Isolation Forest can't
    meaningfully separate inliers/outliers — caller should handle that
    upstream and skip modeling.
    """
    X = df[FEATURE_COLS].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    n = len(df)
    # contamination must stay in (0, 0.5]; clamp for tiny datasets
    safe_contamination = min(max(contamination, 1 / max(n, 2)), 0.5)

    model = IsolationForest(
        n_estimators=200,
        contamination=safe_contamination,
        random_state=seed,
    )
    model.fit(X_scaled)
    return model, scaler, X_scaled


# --------------------------------------------------------------------------
# 3. FRAUD SCORE COMPUTATION
# --------------------------------------------------------------------------
def compute_fraud_scores(df: pd.DataFrame, model, scaler) -> pd.DataFrame:
    """
    Score every source with the trained Isolation Forest and normalize
    the raw decision_function output into a 0-100 "Fraud Likelihood Score"
    (higher = more suspicious). Also assigns a risk tier badge.
    """
    out = df.copy()
    X_scaled = scaler.transform(out[FEATURE_COLS])

    # decision_function: higher = more normal, lower/negative = more anomalous
    raw_scores = model.decision_function(X_scaled)

    # Flip and min-max normalize to 0-100 so higher = more fraud-like
    inverted = -raw_scores
    lo, hi = inverted.min(), inverted.max()
    if hi - lo < 1e-9:
        # all identical (e.g. single source) -> neutral baseline score
        normalized = np.full_like(inverted, 15.0)
    else:
        normalized = (inverted - lo) / (hi - lo) * 100

    out["fraud_score"] = normalized.round(1)
    out["is_outlier"] = model.predict(X_scaled) == -1

    def tier(score):
        if score >= 80:
            return "Critical"
        elif score >= 60:
            return "High"
        elif score >= 35:
            return "Medium"
        return "Low"

    out["risk_tier"] = out["fraud_score"].apply(tier)
    return out.sort_values("fraud_score", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------
# 4. LOCAL INVESTIGATION REPORT GENERATOR (no external API / no LLM call)
# --------------------------------------------------------------------------
FEATURE_LABELS = {
    "click_through_rate": "click-through rate",
    "conversion_rate": "conversion rate",
    "avg_session_duration": "average session duration",
    "click_timing_variance": "click timing variance",
    "ip_diversity_ratio": "IP diversity ratio",
}

# Direction in which a HIGH raw value itself signals fraud risk (vs. a LOW value)
FRAUD_DIRECTION = {
    "click_through_rate": "high",       # inflated CTR = suspicious
    "conversion_rate": "low",           # clicks that never convert = suspicious
    "avg_session_duration": "low",      # near-instant bounces = suspicious
    "click_timing_variance": "low",     # too-regular timing = bot-like
    "ip_diversity_ratio": "low",        # few unique IPs = click farm / proxy pool
}

RECOMMENDATION_COPY = {
    "Critical": ("BLOCK", "Recommend immediate blocking and spend suspension pending manual audit."),
    "High": ("THROTTLE", "Recommend throttling delivery and routing future spend through manual review."),
    "Medium": ("MONITOR", "Recommend continued monitoring with a tightened alert threshold."),
    "Low": ("MONITOR", "No action required beyond standard periodic monitoring."),
}


def generate_investigation_report(source_row: pd.Series, baseline: pd.Series) -> str:
    """
    Build a deterministic, human-readable investigation report entirely
    offline using a rule-based template engine. This function narrates
    numeric findings in plain English — it never re-derives or overrides
    the fraud determination, which already happened in the Isolation
    Forest / compute_fraud_scores step.

    source_row: a single row (Series) from the scored dataframe
    baseline:   mean values per feature across the "clean" (non-outlier)
                population, used for deviation comparisons
    """
    name = source_row["traffic_source"]
    score = source_row["fraud_score"]
    tier = source_row["risk_tier"]

    # Rank features by relative deviation from baseline (most suspicious first)
    deviations = []
    for feat in FEATURE_COLS:
        base_val = baseline[feat] if baseline[feat] != 0 else 1e-6
        pct_dev = (source_row[feat] - baseline[feat]) / abs(base_val) * 100
        deviations.append((feat, pct_dev))

    # Sort by magnitude of deviation, largest first
    deviations.sort(key=lambda x: abs(x[1]), reverse=True)
    top = deviations[:3]

    sentences = []

    # Opening framing sentence
    sentences.append(
        f"{name} carries a Fraud Likelihood Score of {score:.1f}/100, placing it in the "
        f"{tier} risk tier based on its Isolation Forest anomaly profile relative to the rest of the portfolio."
    )

    # Describe the top contributing signals in plain English
    signal_phrases = []
    for feat, pct in top:
        label = FEATURE_LABELS[feat]
        direction_word = "higher" if pct > 0 else "lower"
        expected_bad = FRAUD_DIRECTION[feat]
        flags_as_risk = (
            (expected_bad == "high" and pct > 0) or (expected_bad == "low" and pct < 0)
        )
        qualifier = "a red flag" if flags_as_risk else "within a plausible range"
        signal_phrases.append(
            f"{label} is {abs(pct):.0f}% {direction_word} than the clean-traffic baseline ({qualifier})"
        )

    if signal_phrases:
        sentences.append(
            "The strongest contributing signals are: " + "; ".join(signal_phrases) + "."
        )

    # Interpret the combination
    ctr = source_row["click_through_rate"]
    conv = source_row["conversion_rate"]
    session = source_row["avg_session_duration"]
    ip_div = source_row["ip_diversity_ratio"]
    timing_var = source_row["click_timing_variance"]

    interpretation_bits = []
    if ctr > baseline["click_through_rate"] * 1.5 and conv < baseline["conversion_rate"] * 0.5:
        interpretation_bits.append(
            "an inflated click-through rate paired with a collapsed conversion rate is a classic click-fraud fingerprint"
        )
    if session < baseline["avg_session_duration"] * 0.3:
        interpretation_bits.append(
            "sessions ending almost immediately after the click suggest non-human or scripted traffic"
        )
    if ip_div < baseline["ip_diversity_ratio"] * 0.5:
        interpretation_bits.append(
            "a narrow spread of unique IPs is consistent with a click farm or a shared proxy/VPN pool"
        )
    if timing_var < baseline["click_timing_variance"] * 0.5:
        interpretation_bits.append(
            "unusually regular click timing intervals point toward automated, script-driven clicking rather than organic user behavior"
        )

    if interpretation_bits:
        sentences.append(
            "Taken together, " + "; and ".join(interpretation_bits) + "."
        )
    else:
        sentences.append(
            "No single signal is extreme on its own, but the combined deviation across multiple "
            "dimensions is what pushed this source's anomaly score above the clean-traffic cluster."
        )

    # Recommendation
    action_word, action_sentence = RECOMMENDATION_COPY[tier]
    sentences.append(action_sentence + f" (Suggested action: {action_word}.)")

    return " ".join(sentences)


# --------------------------------------------------------------------------
# 5. BUDGET IMPACT ESTIMATOR
# --------------------------------------------------------------------------
def estimate_budget_impact(df: pd.DataFrame, threshold: float) -> dict:
    """
    Given the scored dataframe and a fraud-score threshold (0-100),
    compute total spend, spend on flagged sources, and projected
    savings if flagged sources were blocked.
    """
    total_spend = df["spend"].sum()
    flagged = df[df["fraud_score"] >= threshold]
    flagged_spend = flagged["spend"].sum()
    clean_spend = total_spend - flagged_spend

    savings_pct = (flagged_spend / total_spend * 100) if total_spend > 0 else 0.0

    return {
        "total_spend": total_spend,
        "flagged_spend": flagged_spend,
        "clean_spend": clean_spend,
        "flagged_count": len(flagged),
        "total_count": len(df),
        "savings_pct": savings_pct,
        "flagged_df": flagged,
    }


# --------------------------------------------------------------------------
# HELPERS
# --------------------------------------------------------------------------
def risk_badge_html(tier: str) -> str:
    cls = {
        "Low": "badge-low",
        "Medium": "badge-medium",
        "High": "badge-high",
        "Critical": "badge-critical",
    }.get(tier, "badge-low")
    return f'<span class="risk-badge {cls}">{tier.upper()}</span>'


@st.cache_data(show_spinner=False)
def _cached_generate(n_sources, anomaly_ratio, seed):
    return generate_traffic_data(n_sources=n_sources, anomaly_ratio=anomaly_ratio, seed=seed)


# --------------------------------------------------------------------------
# SIDEBAR
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛡️ AdSpend Guardian")
    st.markdown('<span class="offline-pill">● RUNS FULLY OFFLINE</span>', unsafe_allow_html=True)
    st.caption(
        "No API keys, no external calls. Detection runs on a local scikit-learn "
        "Isolation Forest; investigation reports are generated by a local "
        "rule-based narrative engine."
    )
    st.divider()

    st.markdown("**Dataset**")
    n_sources = st.slider("Number of traffic sources", 3, 20, 16)
    anomaly_ratio = st.slider("Approx. share of seeded anomalous sources", 0.0, 0.6, 0.25, 0.05)

    if "seed" not in st.session_state:
        st.session_state.seed = 42

    if st.button("🔄 Regenerate dataset", use_container_width=True):
        st.session_state.seed = np.random.default_rng().integers(0, 1_000_000)

    st.divider()
    st.markdown("**Fraud Scoreboard**")
    threshold = st.slider("Fraud-score flag threshold", 0, 100, 60)
    st.caption("Sources at or above this score are treated as 'flagged' throughout the dashboard.")

    st.divider()
    st.caption("Built by Muhammad Ibrar · Portfolio project")


# --------------------------------------------------------------------------
# DATA + MODEL PIPELINE
# --------------------------------------------------------------------------
raw_df = _cached_generate(n_sources, anomaly_ratio, st.session_state.seed)

st.title("AdSpend Guardian")
st.caption("Ad fraud & traffic anomaly detection — modeled on internal Trust & Safety / Ad Quality tooling.")

if len(raw_df) < 3:
    st.warning(
        "⚠️ Isolation Forest needs at least a handful of traffic sources to establish a "
        "meaningful baseline. With fewer than 3 sources, anomaly scores are shown as a "
        "neutral placeholder rather than a real model output. Increase the source count "
        "in the sidebar for a real analysis."
    )

model, scaler, X_scaled = train_anomaly_model(raw_df, contamination=max(anomaly_ratio, 0.05))
scored_df = compute_fraud_scores(raw_df, model, scaler)

# Baseline = mean of non-outlier ("clean") sources, used for deviation narratives
clean_mask = ~scored_df["is_outlier"]
baseline_source = scored_df[clean_mask] if clean_mask.any() else scored_df
baseline = baseline_source[FEATURE_COLS].mean()

flagged_all = scored_df[scored_df["fraud_score"] >= threshold]

if flagged_all.empty:
    st.success("✅ No traffic sources currently exceed the fraud-score threshold. Portfolio looks clean.")

# --------------------------------------------------------------------------
# TABS
# --------------------------------------------------------------------------
tab_overview, tab_scoreboard, tab_investigate, tab_budget = st.tabs(
    ["📊 Traffic Overview", "🚨 Fraud Scoreboard", "🔍 Investigate a Source", "💰 Budget Impact"]
)

# ---- TAB A: TRAFFIC OVERVIEW -----------------------------------------------
with tab_overview:
    st.subheader("Traffic Overview")

    plot_df = scored_df.copy()
    plot_df["status"] = np.where(plot_df["fraud_score"] >= threshold, "Flagged", "Clean")

    color_map = {"Flagged": NEON_RED, "Clean": NEON_CYAN}

    c1, c2 = st.columns(2)

    with c1:
        fig_ctr = px.scatter(
            plot_df,
            x="click_through_rate",
            y="conversion_rate",
            size="spend",
            color="status",
            color_discrete_map=color_map,
            hover_name="traffic_source",
            hover_data={"fraud_score": True, "click_through_rate": ":.3f", "conversion_rate": ":.3f"},
            title="CTR vs. Conversion Rate (bubble size = spend)",
        )
        fig_ctr.update_layout(
            paper_bgcolor=PANEL_BG, plot_bgcolor=PANEL_BG, font_color="#d7e2ee",
            legend_title_text="",
        )
        st.plotly_chart(fig_ctr, use_container_width=True)

    with c2:
        fig_spend = px.bar(
            plot_df.sort_values("spend", ascending=False),
            x="traffic_source",
            y="spend",
            color="status",
            color_discrete_map=color_map,
            title="Spend by Traffic Source",
        )
        fig_spend.update_layout(
            paper_bgcolor=PANEL_BG, plot_bgcolor=PANEL_BG, font_color="#d7e2ee",
            xaxis_tickangle=-40, legend_title_text="",
        )
        st.plotly_chart(fig_spend, use_container_width=True)

    fig_fraud = px.bar(
        plot_df.sort_values("fraud_score", ascending=False),
        x="traffic_source",
        y="fraud_score",
        color="fraud_score",
        color_continuous_scale=["#0d1119", NEON_AMBER, NEON_RED],
        title="Fraud Likelihood Score by Source",
    )
    fig_fraud.add_hline(y=threshold, line_dash="dash", line_color=NEON_CYAN,
                         annotation_text="Flag threshold", annotation_position="top left")
    fig_fraud.update_layout(
        paper_bgcolor=PANEL_BG, plot_bgcolor=PANEL_BG, font_color="#d7e2ee",
        xaxis_tickangle=-40,
    )
    st.plotly_chart(fig_fraud, use_container_width=True)

# ---- TAB B: FRAUD SCOREBOARD ------------------------------------------------
with tab_scoreboard:
    st.subheader("Fraud Scoreboard")
    st.caption("All traffic sources ranked by Fraud Likelihood Score (0-100, higher = more suspicious).")

    display_df = scored_df[[
        "traffic_source", "fraud_score", "risk_tier", "clicks", "impressions",
        "conversions", "click_through_rate", "conversion_rate", "spend", "device_type",
    ]].copy()

    display_df.insert(2, "Risk", display_df["risk_tier"].apply(risk_badge_html))
    render_df = display_df.drop(columns=["risk_tier"]).rename(columns={
        "traffic_source": "Traffic Source",
        "fraud_score": "Fraud Score",
        "clicks": "Clicks",
        "impressions": "Impressions",
        "conversions": "Conversions",
        "click_through_rate": "CTR",
        "conversion_rate": "Conv. Rate",
        "spend": "Spend ($)",
        "device_type": "Device",
    })

    st.markdown(
        render_df.to_html(escape=False, index=False),
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Sources", len(scored_df))
    m2.metric("Flagged Sources", len(flagged_all))
    m3.metric("Critical Tier", int((scored_df["risk_tier"] == "Critical").sum()))
    m4.metric("Avg Fraud Score", f"{scored_df['fraud_score'].mean():.1f}")

# ---- TAB C: INVESTIGATE A SOURCE -------------------------------------------
with tab_investigate:
    st.subheader("Investigate a Source")

    # Default to the highest-scoring source for convenience
    options = scored_df["traffic_source"].tolist()
    default_idx = 0
    selected_source = st.selectbox("Select a traffic source to investigate", options, index=default_idx)

    row = scored_df[scored_df["traffic_source"] == selected_source].iloc[0]

    badge_col, score_col = st.columns([1, 3])
    with badge_col:
        st.markdown(risk_badge_html(row["risk_tier"]), unsafe_allow_html=True)
    with score_col:
        st.markdown(f"**Fraud Likelihood Score: `{row['fraud_score']:.1f}` / 100**")

    st.markdown("#### Feature-Level Deviation from Clean-Traffic Baseline")

    dev_rows = []
    for feat in FEATURE_COLS:
        base_val = baseline[feat] if baseline[feat] != 0 else 1e-6
        pct_dev = (row[feat] - baseline[feat]) / abs(base_val) * 100
        dev_rows.append({"feature": FEATURE_LABELS[feat], "pct_deviation": pct_dev})
    dev_df = pd.DataFrame(dev_rows).sort_values("pct_deviation", key=abs, ascending=False)

    fig_dev = go.Figure(go.Bar(
        x=dev_df["pct_deviation"],
        y=dev_df["feature"],
        orientation="h",
        marker_color=[NEON_RED if v > 0 else NEON_CYAN for v in dev_df["pct_deviation"]],
    ))
    fig_dev.update_layout(
        paper_bgcolor=PANEL_BG, plot_bgcolor=PANEL_BG, font_color="#d7e2ee",
        xaxis_title="% deviation from baseline", yaxis_title="",
        title=f"Contributing Anomaly Signals — {selected_source}",
    )
    st.plotly_chart(fig_dev, use_container_width=True)

    st.markdown("#### Investigation Report")
    st.caption(
        "Generated locally by a rule-based narrative engine from the numeric findings above — "
        "no external API call, no LLM. The engine narrates the model's determination; it does "
        "not make or override it."
    )

    report_text = generate_investigation_report(row, baseline)
    st.markdown(f'<div class="report-box">{report_text}</div>', unsafe_allow_html=True)

# ---- TAB D: BUDGET IMPACT --------------------------------------------------
with tab_budget:
    st.subheader("Budget Impact")
    st.caption(f"Estimated savings if all sources at or above a fraud score of {threshold} were blocked.")

    impact = estimate_budget_impact(scored_df, threshold)

    b1, b2, b3 = st.columns(3)
    b1.metric("Total Ad Spend", f"${impact['total_spend']:,.0f}")
    b2.metric("Spend on Flagged Sources", f"${impact['flagged_spend']:,.0f}")
    b3.metric("Projected Savings", f"{impact['savings_pct']:.1f}%")

    before_after = pd.DataFrame({
        "Scenario": ["Before (all traffic)", "After (flagged sources blocked)"],
        "Spend": [impact["total_spend"], impact["clean_spend"]],
    })

    fig_impact = px.bar(
        before_after, x="Scenario", y="Spend", color="Scenario",
        color_discrete_sequence=[NEON_RED, NEON_GREEN],
        title="Spend: Before vs. After Blocking Flagged Sources",
        text_auto=".2s",
    )
    fig_impact.update_layout(
        paper_bgcolor=PANEL_BG, plot_bgcolor=PANEL_BG, font_color="#d7e2ee", showlegend=False,
    )
    st.plotly_chart(fig_impact, use_container_width=True)

    if impact["flagged_count"] > 0:
        st.markdown("#### Flagged Sources Driving This Estimate")
        st.dataframe(
            impact["flagged_df"][["traffic_source", "fraud_score", "spend"]]
                .rename(columns={"traffic_source": "Traffic Source", "fraud_score": "Fraud Score", "spend": "Spend ($)"})
                .sort_values("Fraud Score", ascending=False),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No sources are currently flagged at this threshold — no blocking action needed.")

# --------------------------------------------------------------------------
# FOOTER
# --------------------------------------------------------------------------
st.divider()
st.caption(
    "AdSpend Guardian is a synthetic-data portfolio demo. Anomaly detection uses scikit-learn's "
    "Isolation Forest; no real advertiser or platform data is used or transmitted. "
    "Runs fully offline — no API keys required."
)