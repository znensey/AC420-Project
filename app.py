
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
from pathlib import Path

# Page setup

st.set_page_config(
    page_title="Stock Price Decline Analysis",
    layout="wide",
    initial_sidebar_state="expanded"
)

NAVY = "#23374D"
BLUE = "#64829C"
TEAL = "#52796F"
BURGUNDY = "#934B50"
GOLD = "#B5A078"
BACKGROUND = "#F7F7F4"

st.markdown("""
<style>
    .stApp {
        background-color: #F7F7F4;
        color: #23374D;
    }

    [data-testid="stSidebar"] {
        background-color: #E9EDF0;
    }

    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #DDE2E6;
        border-radius: 5px;
        padding: 18px;
    }

    [data-testid="stMetricValue"] {
        color: #23374D;
        font-size: 29px;
    }

    [data-testid="stMetricLabel"] {
        color: #566575;
    }

    h1, h2, h3 {
        color: #23374D;
        font-weight: 500;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
        border-bottom: 1px solid #DDE2E6;
    }

    .stTabs [data-baseweb="tab"] {
        font-size: 15px;
        padding: 12px 4px;
    }

    .stTabs [aria-selected="true"] {
        color: #23374D;
        font-weight: 600;
    }

    .stTabs [data-baseweb="tab-highlight"] {
        background-color: #23374D;
    }

    .block-container {
        padding-top: 2.5rem;
        padding-bottom: 2rem;
        max-width: 1450px;
    }
</style>
""", unsafe_allow_html=True)


# Load saved files

BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_model():
    model = joblib.load(BASE_DIR / "logistic_model.pkl")
    scaler = joblib.load(BASE_DIR / "scaler.pkl")
    features = joblib.load(BASE_DIR / "features.pkl")
    threshold = joblib.load(BASE_DIR / "threshold.pkl")

    return model, scaler, list(features), float(threshold)


@st.cache_data
def load_data():
    df = pd.read_csv(BASE_DIR / "dashboard_data.csv")
    return df.sort_values("Company_Name").reset_index(drop=True)


model, scaler, features, threshold = load_model()
data = load_data()


# Financial ratio information

ratio_names = {
    "ROA": "Return on Assets",
    "EBIT_to_Assets": "EBIT / Total Assets",
    "Retained_Earnings_to_Assets":
        "Retained Earnings / Total Assets",
    "Liabilities_to_Assets":
        "Total Liabilities / Total Assets",
    "Current_Ratio": "Current Ratio",
    "Working_Capital_to_Assets":
        "Working Capital / Total Assets",
    "Cash_Flow_to_Assets":
        "Operating Cash Flow / Total Assets",
    "Asset_Turnover": "Asset Turnover"
}

ratio_categories = {
    "ROA": "Profitability",
    "EBIT_to_Assets": "Profitability",
    "Retained_Earnings_to_Assets": "Profitability",
    "Liabilities_to_Assets": "Leverage",
    "Current_Ratio": "Liquidity",
    "Working_Capital_to_Assets": "Liquidity",
    "Cash_Flow_to_Assets": "Cash Flow",
    "Asset_Turnover": "Efficiency"
}

ratio_formulas = {
    "ROA": "Net Income / Total Assets",
    "EBIT_to_Assets": "EBIT / Total Assets",
    "Retained_Earnings_to_Assets":
        "Retained Earnings / Total Assets",
    "Liabilities_to_Assets":
        "Total Liabilities / Total Assets",
    "Current_Ratio":
        "Current Assets / Current Liabilities",
    "Working_Capital_to_Assets":
        "(Current Assets - Current Liabilities) / Total Assets",
    "Cash_Flow_to_Assets":
        "Operating Cash Flow / Total Assets",
    "Asset_Turnover": "Revenue / Total Assets"
}


def format_ratio(feature, value):
    if pd.isna(value):
        return "N/A"

    if feature in ["Current_Ratio", "Asset_Turnover"]:
        return f"{value:.2f}x"

    return f"{value:.2%}"


def style_chart(fig, height=350):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(
            family="Arial",
            size=13,
            color=NAVY
        ),
        margin=dict(l=20, r=25, t=35, b=35),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0
        )
    )

    fig.update_xaxes(
        showgrid=False,
        linecolor="#DDE2E6"
    )

    fig.update_yaxes(
        gridcolor="#E9EDF0",
        zerolinecolor="#DDE2E6"
    )

    return fig


# Calculate model probabilities for all companies

@st.cache_data
def calculate_probabilities(_model, _scaler, df, features):
    result = df.copy()

    values = result[features].to_numpy(dtype=float)
    valid = np.isfinite(values).all(axis=1)

    result["Predicted_Probability"] = np.nan

    if valid.any():
        scaled = _scaler.transform(
            result.loc[valid, features]
        )

        result.loc[valid, "Predicted_Probability"] = (
            _model.predict_proba(scaled)[:, 1]
        )

    return result


data = calculate_probabilities(
    model, scaler, data, features
)

data = data.dropna(
    subset=["Predicted_Probability"]
).copy()

data["Company_Label"] = (
    data["Company_Name"].astype(str)
    + " ("
    + data["Company_ID"].astype(str)
    + ")"
)


# Sidebar

st.sidebar.header("Company Selection")

selected_company = st.sidebar.selectbox(
    "Search company",
    data["Company_Label"].tolist()
)

company = data.loc[
    data["Company_Label"] == selected_company
].iloc[0]

company_name = company["Company_Name"]
fiscal_year = int(company["Fiscal_Year"])
industry_code = company["Historical_Industry_Code"]
probability = float(company["Predicted_Probability"])

risk_class = (
    "High Risk"
    if probability >= threshold
    else "Low Risk"
)

risk_color = (
    BURGUNDY
    if probability >= threshold
    else TEAL
)

industry_label = (
    str(int(industry_code))
    if pd.notna(industry_code)
    else "Unavailable"
)

st.sidebar.divider()

st.sidebar.subheader("Company Details")
st.sidebar.write(f"**Company:** {company_name}")
st.sidebar.write(f"**Fiscal Year:** {fiscal_year}")
st.sidebar.write(f"**SIC Code:** {industry_label}")
st.sidebar.write(
    f"**Outcome Year:** {fiscal_year + 3}"
)

st.sidebar.divider()

st.sidebar.subheader("Model Parameters")
st.sidebar.write("Logistic Regression")
st.sidebar.write("Three-year prediction horizon")
st.sidebar.write("40% stock price decline")
st.sidebar.write(
    f"{threshold:.0%} classification threshold"
)

st.sidebar.divider()

st.sidebar.caption(
    f"{len(data):,} companies available"
)

st.sidebar.caption(
    "Source: WRDS Compustat North America"
)


# Industry peer selection

if pd.notna(industry_code):
    peers = data[
        (data["Historical_Industry_Code"] == industry_code)
        & (data["Fiscal_Year"] == fiscal_year)
        & (data["Company_ID"] != company["Company_ID"])
    ].copy()

else:
    peers = data.iloc[0:0].copy()

peer_count = len(peers)

industry_probability = (
    peers["Predicted_Probability"].median()
    if peer_count > 0
    else np.nan
)

peer_medians = peers[features].median()

industry_difference = (
    probability - industry_probability
    if pd.notna(industry_probability)
    else np.nan
)

peer_high_risk = (
    (peers["Predicted_Probability"] >= threshold).mean()
    if peer_count > 0
    else np.nan
)


# Main page header

st.title("Stock Price Decline Analysis")

st.caption(
    "AC420 | Boston University | "
    "Financial Statement Analysis and Predictive Modeling"
)

st.divider()

st.header(company_name)

st.caption(
    f"Fiscal Year {fiscal_year}  |  "
    f"SIC {industry_label}  |  "
    f"Outcome Year {fiscal_year + 3}"
)

if fiscal_year < 2024:
    st.warning(
        "The selected company has historical financial data. "
        "Results reflect the displayed fiscal year, "
        "not current market conditions."
    )


# Dashboard navigation

overview, risk, financials, industry, performance = st.tabs([
    "Company Overview",
    "Risk Analysis",
    "Financial Ratios",
    "Industry Comparison",
    "Model Performance"
])


# TAB 1: Company Overview

with overview:

    st.subheader("Risk Summary")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Estimated Decline Probability",
        f"{probability:.1%}"
    )

    c2.metric(
        "Risk Classification",
        risk_class
    )

    c3.metric(
        "Industry Median",
        f"{industry_probability:.1%}"
        if pd.notna(industry_probability)
        else "N/A"
    )

    c4.metric(
        "Industry Peers",
        f"{peer_count:,}"
    )

    st.write("")

    left, right = st.columns([1.4, 1])

    with left:

        st.subheader("Estimated Risk Comparison")

        labels = [company_name]
        values = [probability]
        colors = [risk_color]

        if pd.notna(industry_probability):
            labels.append("Industry Median")
            values.append(industry_probability)
            colors.append(BLUE)

        fig = go.Figure(go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1%}" for v in values],
            textposition="outside",
            cliponaxis=False
        ))

        fig.add_vline(
            x=threshold,
            line_color=GOLD,
            line_dash="dash",
            annotation_text="Threshold",
            annotation_position="top"
        )

        fig.update_xaxes(
            range=[0, 1.12],
            tickformat=".0%",
            title="Estimated Probability"
        )

        fig.update_yaxes(
            autorange="reversed"
        )

        st.plotly_chart(
            style_chart(fig, 290),
            use_container_width=True
        )

    with right:

        st.subheader("Interpretation")

        st.write(
            f"The model estimates a **{probability:.1%} "
            f"probability** of a stock price decline of "
            f"at least 40% over the three fiscal years "
            f"following {fiscal_year}."
        )

        st.write(
            f"The company is classified as **{risk_class}** "
            f"based on the {threshold:.0%} probability threshold."
        )

        if pd.notna(industry_difference):

            direction = (
                "above"
                if industry_difference >= 0
                else "below"
            )

            st.write(
                f"Estimated risk is "
                f"**{abs(industry_difference) * 100:.1f} "
                f"percentage points {direction}** "
                f"the industry median."
            )

        else:
            st.write(
                "An industry benchmark is not available "
                "for this company and fiscal year."
            )

        st.caption(
            "Model classifications are screening indicators "
            "rather than investment recommendations."
        )

    st.divider()

    st.subheader("Key Financial Indicators")

    key_ratios = [
        "ROA",
        "Current_Ratio",
        "Liabilities_to_Assets",
        "Cash_Flow_to_Assets"
    ]

    columns = st.columns(4)

    for col, feature in zip(columns, key_ratios):
        col.metric(
            ratio_names[feature],
            format_ratio(feature, company[feature])
        )

    st.write("")

    st.subheader("Financial Profile")

    summary = []

    for feature in features:
        summary.append({
            "Financial Ratio": ratio_names[feature],
            "Category": ratio_categories[feature],
            "Company": format_ratio(
                feature, company[feature]
            ),
            "Industry Median": format_ratio(
                feature, peer_medians.get(feature, np.nan)
            )
        })

    st.dataframe(
        pd.DataFrame(summary),
        hide_index=True,
        use_container_width=True
    )


# TAB 2: Risk Analysis

with risk:

    st.subheader("Predicted Stock Price Decline")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Estimated Probability",
        f"{probability:.2%}"
    )

    c2.metric(
        "Classification Threshold",
        f"{threshold:.0%}"
    )

    c3.metric(
        "Risk Classification",
        risk_class
    )

    st.write("")

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=[probability],
        y=["Estimated Risk"],
        orientation="h",
        marker_color=risk_color,
        text=[f"{probability:.1%}"],
        textposition="outside",
        cliponaxis=False
    ))

    fig.add_vrect(
        x0=0,
        x1=threshold,
        fillcolor=TEAL,
        opacity=0.08,
        line_width=0,
        layer="below"
    )

    fig.add_vrect(
        x0=threshold,
        x1=1,
        fillcolor=BURGUNDY,
        opacity=0.08,
        line_width=0,
        layer="below"
    )

    fig.add_vline(
        x=threshold,
        line_color=NAVY,
        line_dash="dash",
        annotation_text=f"{threshold:.0%} Threshold"
    )

    fig.update_xaxes(
        range=[0, 1.1],
        tickformat=".0%",
        title="Probability of Severe Decline"
    )

    st.plotly_chart(
        style_chart(fig, 230),
        use_container_width=True
    )

    st.caption(
        "The classification threshold determines the risk "
        "label. It does not change the definition of a "
        "severe stock price decline."
    )

    st.divider()

    st.subheader("Company-Specific Risk Factors")

    company_input = pd.DataFrame(
        [company[features].astype(float).values],
        columns=features
    )

    standardized = scaler.transform(company_input)[0]

    contributions = standardized * model.coef_[0]

    contribution_table = pd.DataFrame({
        "Financial Ratio": [
            ratio_names[f] for f in features
        ],
        "Contribution": contributions
    }).sort_values("Contribution")

    fig = go.Figure(go.Bar(
        x=contribution_table["Contribution"],
        y=contribution_table["Financial Ratio"],
        orientation="h",
        marker_color=[
            BURGUNDY if v > 0 else TEAL
            for v in contribution_table["Contribution"]
        ],
        text=[
            f"{v:.3f}"
            for v in contribution_table["Contribution"]
        ],
        textposition="auto"
    ))

    fig.add_vline(
        x=0,
        line_color=NAVY,
        line_width=1
    )

    fig.update_xaxes(
        title="Contribution to Predicted Log-Odds"
    )

    st.plotly_chart(
        style_chart(fig, 430),
        use_container_width=True
    )

    st.caption(
        "Contributions are calculated by multiplying each "
        "standardized company ratio by its logistic regression "
        "coefficient. Positive contributions increase predicted "
        "log-odds relative to the model intercept; negative "
        "contributions decrease them."
    )

    largest_positive = contribution_table[
        contribution_table["Contribution"] > 0
    ].sort_values(
        "Contribution", ascending=False
    )

    largest_negative = contribution_table[
        contribution_table["Contribution"] < 0
    ].sort_values("Contribution")

    left, right = st.columns(2)

    with left:
        st.markdown("**Largest positive contribution**")

        if len(largest_positive) > 0:
            st.write(
                largest_positive.iloc[0]["Financial Ratio"]
            )
        else:
            st.write("None")

    with right:
        st.markdown("**Largest negative contribution**")

        if len(largest_negative) > 0:
            st.write(
                largest_negative.iloc[0]["Financial Ratio"]
            )
        else:
            st.write("None")

    st.caption(
        "These contributions explain the model calculation, "
        "not causal relationships or percentage-point "
        "changes in probability."
    )


# TAB 3: Financial Ratios

with financials:

    st.subheader("Financial Statement Ratios")

    st.write(
        "The eight predictors capture profitability, "
        "liquidity, leverage, cash flow and asset efficiency."
    )

    categories = [
        "Profitability",
        "Liquidity",
        "Leverage",
        "Cash Flow",
        "Efficiency"
    ]

    for category in categories:

        st.markdown(f"**{category}**")

        category_features = [
            f for f in features
            if ratio_categories[f] == category
        ]

        columns = st.columns(3)

        for col, feature in zip(
            columns, category_features
        ):

            col.metric(
                ratio_names[feature],
                format_ratio(feature, company[feature])
            )

        st.write("")

    st.divider()

    st.subheader("Financial Ratio Comparison")

    selected_ratio = st.selectbox(
        "Select financial ratio",
        features,
        format_func=lambda f: ratio_names[f]
    )

    company_value = float(company[selected_ratio])
    median_value = peer_medians.get(
        selected_ratio, np.nan
    )

    labels = [company_name]
    values = [company_value]
    colors = [NAVY]

    if pd.notna(median_value):
        labels.append("Industry Median")
        values.append(median_value)
        colors.append(BLUE)

    fig = go.Figure(go.Bar(
        x=labels,
        y=values,
        marker_color=colors,
        text=[
            format_ratio(selected_ratio, v)
            for v in values
        ],
        textposition="auto"
    ))

    if selected_ratio not in [
        "Current_Ratio", "Asset_Turnover"
    ]:
        fig.update_yaxes(tickformat=".0%")

    fig.update_yaxes(
        title=ratio_names[selected_ratio]
    )

    st.plotly_chart(
        style_chart(fig, 380),
        use_container_width=True
    )

    st.caption(
        f"Calculation: {ratio_formulas[selected_ratio]}"
    )

    st.divider()

    st.subheader("Ratio Definitions")

    definitions = pd.DataFrame({
        "Financial Ratio": [
            ratio_names[f] for f in features
        ],
        "Category": [
            ratio_categories[f] for f in features
        ],
        "Calculation": [
            ratio_formulas[f] for f in features
        ]
    })

    st.dataframe(
        definitions,
        hide_index=True,
        use_container_width=True
    )


# TAB 4: Industry Comparison

with industry:

    st.subheader("Industry Benchmarking")

    st.caption(
        f"Historical SIC Code: {industry_label} | "
        f"Fiscal Year: {fiscal_year}"
    )

    if peer_count == 0:

        st.info(
            "No matching industry peers are available "
            "for this company and fiscal year."
        )

    else:

        percentile = (
            (peers["Predicted_Probability"] < probability).sum()
            + 0.5 * (
                peers["Predicted_Probability"] == probability
            ).sum()
        ) / peer_count

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Industry Peers",
            f"{peer_count:,}"
        )

        c2.metric(
            "Median Estimated Risk",
            f"{industry_probability:.1%}"
        )

        c3.metric(
            "High Risk Peers",
            f"{peer_high_risk:.1%}"
        )

        c4.metric(
            "Company Risk Percentile",
            f"{percentile:.0%}"
        )

        if peer_count < 5:
            st.warning(
                "Fewer than five industry peers are available. "
                "Benchmark comparisons may be unreliable."
            )

        st.write("")

        st.subheader("Industry Risk Distribution")

        fig = go.Figure(go.Histogram(
            x=peers["Predicted_Probability"],
            nbinsx=20,
            marker_color=BLUE,
            opacity=0.85,
            name="Industry Peers"
        ))

        fig.add_vline(
            x=probability,
            line_color=BURGUNDY,
            line_width=3,
            annotation_text="Selected Company",
            annotation_position="top left"
        )

        fig.add_vline(
            x=industry_probability,
            line_color=TEAL,
            line_dash="dash",
            annotation_text="Industry Median",
            annotation_position="top right"
        )

        fig.update_xaxes(
            tickformat=".0%",
            title="Estimated Decline Probability",
            range=[0, 1]
        )

        fig.update_yaxes(
            title="Number of Companies"
        )

        st.plotly_chart(
            style_chart(fig, 380),
            use_container_width=True
        )

        st.divider()

        st.subheader("Industry Peer Rankings")

        ranking = pd.concat(
            [peers, company.to_frame().T],
            ignore_index=True
        )

        ranking["Predicted_Probability"] = pd.to_numeric(
            ranking["Predicted_Probability"]
        )

        ranking = ranking.sort_values(
            "Predicted_Probability",
            ascending=False
        ).reset_index(drop=True)

        ranking["Rank"] = ranking.index + 1

        ranking["Risk Classification"] = np.where(
            ranking["Predicted_Probability"] >= threshold,
            "High Risk",
            "Low Risk"
        )

        selected_rank = ranking.loc[
            ranking["Company_ID"] == company["Company_ID"],
            "Rank"
        ].iloc[0]

        st.write(
            f"**{company_name} ranks {selected_rank} "
            f"out of {len(ranking)} companies** "
            f"when ordered from highest to lowest "
            f"estimated decline risk."
        )

        ranking["Company"] = ranking[
            "Company_Name"
        ].astype(str)

        ranking.loc[
            ranking["Company_ID"] == company["Company_ID"],
            "Company"
        ] += " (Selected)"

        ranking["Estimated Probability"] = ranking[
            "Predicted_Probability"
        ].map(lambda x: f"{x:.2%}")

        st.dataframe(
            ranking[[
                "Rank",
                "Company",
                "Estimated Probability",
                "Risk Classification"
            ]],
            hide_index=True,
            use_container_width=True,
            height=400
        )

        st.divider()

        st.subheader("Financial Ratio Benchmarks")

        comparison = []

        for feature in features:

            comparison.append({
                "Financial Ratio": ratio_names[feature],
                "Company": format_ratio(
                    feature, company[feature]
                ),
                "Industry Median": format_ratio(
                    feature, peer_medians[feature]
                ),
                "Industry 25th Percentile": format_ratio(
                    feature, peers[feature].quantile(0.25)
                ),
                "Industry 75th Percentile": format_ratio(
                    feature, peers[feature].quantile(0.75)
                )
            })

        st.dataframe(
            pd.DataFrame(comparison),
            hide_index=True,
            use_container_width=True
        )

        st.caption(
            "Industry benchmarks are calculated using available "
            "companies with the same historical SIC code and "
            "fiscal year. The selected company is excluded "
            "from benchmark calculations. The dataset contains "
            "one latest available observation per company, "
            "so this is not a complete historical industry sample."
        )


# TAB 5: Model Performance

with performance:

    st.subheader("Logistic Regression Results")

    st.caption(
        "Performance on the held-out chronological test set"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Accuracy", "60.34%")
    c2.metric("Precision", "49.73%")
    c3.metric("Recall", "59.33%")

    c4, c5, c6 = st.columns(3)

    c4.metric("F1 Score", "0.5411")
    c5.metric("ROC-AUC", "0.6307")
    c6.metric(
        "Classification Threshold",
        f"{threshold:.0%}"
    )

    st.write("")

    st.subheader("Classification Performance")

    metrics = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC"
        ],
        "Value": [
            0.6034,
            0.4973,
            0.5933,
            0.5411,
            0.6307
        ]
    })

    fig = go.Figure(go.Bar(
        x=metrics["Metric"],
        y=metrics["Value"],
        marker_color=[
            NAVY, BLUE, TEAL, GOLD, BURGUNDY
        ],
        text=[
            f"{v:.3f}" for v in metrics["Value"]
        ],
        textposition="outside"
    ))

    fig.update_yaxes(
        range=[0, 1],
        title="Score"
    )

    st.plotly_chart(
        style_chart(fig, 340),
        use_container_width=True
    )

    st.write(
        "The model identifies approximately 59% of severe "
        "decline cases in the test sample. Approximately "
        "half of the companies classified as high risk "
        "experienced the defined decline."
    )

    st.caption(
        "Accuracy is slightly below the majority-class "
        "baseline of 60.59%. The ROC-AUC of 0.6307 "
        "indicates modest discriminatory performance."
    )

    st.divider()

    st.subheader("Regression Coefficients")

    coefficient_data = pd.DataFrame({
        "Financial Ratio": [
            ratio_names[f] for f in features
        ],
        "Coefficient": model.coef_[0]
    }).sort_values("Coefficient")

    fig = go.Figure(go.Bar(
        x=coefficient_data["Coefficient"],
        y=coefficient_data["Financial Ratio"],
        orientation="h",
        marker_color=[
            BURGUNDY if v > 0 else TEAL
            for v in coefficient_data["Coefficient"]
        ],
        text=[
            f"{v:.3f}"
            for v in coefficient_data["Coefficient"]
        ],
        textposition="auto"
    ))

    fig.add_vline(
        x=0,
        line_color=NAVY,
        line_width=1
    )

    fig.update_xaxes(
        title="Standardized Regression Coefficient"
    )

    st.plotly_chart(
        style_chart(fig, 430),
        use_container_width=True
    )

    st.caption(
        "Positive coefficients are associated with higher "
        "estimated decline risk, holding the remaining "
        "predictors constant. Coefficients are not causal "
        "effects, and correlated financial ratios may "
        "complicate their interpretation."
    )

    st.divider()

    st.subheader("Sample and Methodology")

    sample_summary = pd.DataFrame({
        "Description": [
            "Data Source",
            "Total Modeling Observations",
            "Unique Companies",
            "Training Period",
            "Training Observations",
            "Excluded Fiscal Years",
            "Testing Period",
            "Testing Observations",
            "Number of Predictors",
            "Model",
            "Target Variable"
        ],
        "Details": [
            "WRDS Compustat North America",
            "28,792",
            "5,525",
            "2015–2017",
            "10,531",
            "2018–2020",
            "2021 onward",
            "7,506",
            "8",
            "Logistic Regression",
            "Three-year stock price decline of at least 40%"
        ]
    })

    st.dataframe(
        sample_summary,
        hide_index=True,
        use_container_width=True
    )

    st.write("")

    with st.expander("Target Variable Construction"):

        st.write(
            "Fiscal-year-end stock prices were adjusted "
            "for stock splits and matched to prices "
            "three fiscal years later."
        )

        st.latex(
            r"R_{i,t} = "
            r"\frac{P_{i,t+3}^{adj}}{P_{i,t}^{adj}} - 1"
        )

        st.latex(
            r"Y_{i,t} = "
            r"\begin{cases}"
            r"1 & R_{i,t} \leq -0.40 \\"
            r"0 & R_{i,t} > -0.40"
            r"\end{cases}"
        )

        st.write(
            "Observations without an available future "
            "stock price were excluded from modeling."
        )

    with st.expander("Model Specification"):

        st.write(
            "The eight financial ratios were standardized "
            "using the training sample. The same scaler "
            "was applied to the test sample."
        )

        st.latex(
            r"P(Y=1 \mid X) = "
            r"\frac{1}{1+e^{-(\beta_0+\sum_{j=1}^{8}"
            r"\beta_j X_j)}}"
        )

        st.write(
            "The model was trained using logistic regression. "
            "A 30% classification threshold was selected "
            "based on F1 scores calculated from training-set "
            "predictions."
        )

    with st.expander("Training and Testing Approach"):

        st.write(
            "A chronological split was used to evaluate "
            "performance on later financial observations."
        )

        st.write(
            "Fiscal years 2018–2020 were excluded to "
            "reduce overlap between training and testing "
            "outcome periods."
        )

    with st.expander("Model Limitations"):

        st.markdown("""
        - The model has modest predictive performance.
        - Estimated probabilities have not been independently
          validated for calibration.
        - Threshold selection was based on in-sample training
          predictions.
        - Excluding companies with missing future prices may
          introduce selection bias.
        - Financial statements may not have been available
          at the fiscal year-end prediction date.
        - Stock price returns exclude dividends.
        - Financial ratios may be correlated with one another.
        - Historical observations may include inactive or
          delisted companies.
        - Industry comparisons are limited to the available
          dashboard sample.
        """)


# Footer

st.divider()

st.caption(
    "AC420 | Boston University | "
    "Data Source: WRDS Compustat North America"
)

st.caption(
    "Developed for academic purposes. "
    "Results should not be interpreted as investment advice."
)
