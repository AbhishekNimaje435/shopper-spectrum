import base64
import html
import os

import joblib
import numpy as np
import plotly.graph_objects as go
import streamlit as st


st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(ROOT, "assets")

SEGMENTS = ["High-Value", "Regular", "Occasional", "At-Risk"]
SEG_COLORS = {
    "High-Value": "#1687f8",
    "Regular": "#a83df1",
    "Occasional": "#ffb52e",
    "At-Risk": "#36c5a3",
}
SEG_DESC = {
    "High-Value": "They spend more and bring high revenue.",
    "Regular": "Steady buyers, not premium.",
    "Occasional": "Buy now and then.",
    "At-Risk": "Haven't bought in a long time.",
}
PAGES = {
    "Home": "🏠",
    "Customer Segmentation": "👥",
    "Product Recommendation": "🛒",
    "Analytics & Insights": "📊",
    "About Project": "ℹ️",
}

CHART_FONT = dict(family="Inter", size=12, color="#172044")
CHART_GRID = "#e8edf8"


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def clean_name(text):
    """Extra spaces hatakar uppercase karta hai, taaki lookup match ho."""
    return " ".join(str(text).split()).upper()


def asset_path(stem):
    for ext in (".webp", ".png", ".jpg", ".jpeg"):
        path = os.path.join(ASSETS, stem + ext)
        if os.path.isfile(path):
            return path
    return None


def image_data_uri(stem):
    path = asset_path(stem)
    if not path:
        return ""
    mime = {".png": "image/png", ".webp": "image/webp"}.get(
        os.path.splitext(path)[1].lower(), "image/jpeg")
    with open(path, "rb") as f:
        return f"data:{mime};base64,{base64.b64encode(f.read()).decode()}"


@st.cache_resource
def load_artifacts():
    seg = joblib.load(os.path.join(ROOT, "segment_model.pkl"))
    raw_rec = joblib.load(os.path.join(ROOT, "recommender.pkl"))
    stats = joblib.load(os.path.join(ROOT, "dashboard_stats.pkl"))

    # Product names clean karo: dataset mein extra spaces hain
    cleaned = {}
    for key, similar in raw_rec["top5"].items():
        ckey = clean_name(key)
        if ckey not in cleaned:
            cleaned[ckey] = [clean_name(p) for p in similar[:5]]
    rec = {"top5": cleaned}

    return seg, rec, stats


try:
    seg, rec, stats = load_artifacts()
except Exception as exc:
    st.error(
        "Model ya stats files load nahi hui. segment_model.pkl, recommender.pkl "
        "aur dashboard_stats.pkl app.py ke saath same folder mein honi chahiye."
    )
    st.caption(f"Detail: {type(exc).__name__}: {exc}")
    st.stop()


# ---------------------------------------------------------
# Derived numbers (all from real data)
# ---------------------------------------------------------

TOTAL_SEG = sum(stats["segments"].values()) or 1
SHARE = {s: stats["segments"][s] / TOTAL_SEG * 100 for s in SEGMENTS}
MONTHS = stats["months"]
REVENUE_M = stats["revenue_m"]
ORDERS_M = stats["orders_m"]

if len(REVENUE_M) >= 3 and REVENUE_M[-3] > 0:
    GROWTH = (REVENUE_M[-2] / REVENUE_M[-3] - 1) * 100
    GROWTH_TXT = f"{GROWTH:+.1f}% {MONTHS[-2]} vs {MONTHS[-3]}"
else:
    GROWTH_TXT = ""


# ---------------------------------------------------------
# CSS
# ---------------------------------------------------------

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: #f4f6ff; color: #101a45; }
[data-testid="stHeader"], #MainMenu, footer { visibility: hidden; }
.block-container { max-width: 100%; padding: 14px 24px 20px; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #10112f 0%, #12163e 62%, #101b4d 100%);
}
section[data-testid="stSidebar"] > div:first-child { padding: 18px 16px 16px; }

.brand { text-align: center; padding: 4px 4px 12px; }
.brand-logo { font-size: 56px; line-height: 1.15; }
.brand-name { font-size: 27px; line-height: 1.02; font-weight: 900; color: #ffffff;
              letter-spacing: -1px; margin-top: 6px; }
.brand-name span { background: linear-gradient(90deg, #d18aff, #20c6ff);
                   -webkit-background-clip: text; color: transparent; }
.brand-tag { font-size: 12px; color: #d5d5f1; font-style: italic; line-height: 1.5; margin-top: 14px; }
.side-sep { height: 1px; background: #34365e; margin: 18px 4px 16px; }

div[data-testid="stRadio"] > label { display: none !important; }
div[data-testid="stRadio"] [role="radiogroup"] { gap: 8px; }
div[data-testid="stRadio"] [role="radiogroup"] label {
    display: flex !important; align-items: center !important;
    padding: 11px 12px !important; min-height: 42px;
    border: 1px solid transparent !important; border-radius: 13px !important;
    background: transparent !important; cursor: pointer;
    transition: background-color .2s ease;
}
div[data-testid="stRadio"] [role="radiogroup"] label > div:first-child { display: none !important; }
div[data-testid="stRadio"] [role="radiogroup"] label:hover { background: #292d5b !important; }
div[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(100deg, #9835ed, #3824a4) !important;
    border-color: #a75cff !important;
}
div[data-testid="stRadio"] [role="radiogroup"] label p {
    color: #ffffff !important; font-size: 13px !important; font-weight: 600 !important; margin: 0;
}

.powered-side {
    border: 1px solid #383a72; background: #151a43; border-radius: 14px;
    text-align: center; color: #eeeaff; font-size: 11px; padding: 13px 5px; margin-top: 10px;
}
.version { text-align: center; color: #c5c5e5; font-size: 11px; margin-top: 10px; }

/* ---------- Top bar ---------- */
.topbar { height: 48px; display: flex; align-items: center; justify-content: space-between; margin-bottom: 12px; }
.search-pill { background: #ffffff; border: 1px solid #dce2f7; border-radius: 25px;
               padding: 10px 17px; color: #6e7898; font-size: 12px; width: 390px; }
.status-pill { background: #f0fff8; border: 1px solid #ccefe0; color: #126d52;
               border-radius: 25px; padding: 10px 17px; font-size: 11px; font-weight: 800; }
.user-pill { background: linear-gradient(140deg, #3969ef, #6639d6); border-radius: 50%;
             width: 42px; height: 42px; color: white; text-align: center; padding-top: 9px; }

/* ---------- Hero ---------- */
.hero { height: 213px; border-radius: 17px; border: 1px solid #d7def8; overflow: hidden;
        background: linear-gradient(90deg, #f8faff 0%, #f1f3ff 48%, #e8eaff 100%);
        position: relative; display: flex; align-items: center; margin-bottom: 18px; }
.hero-copy { padding: 22px 28px; position: relative; z-index: 2; width: 62%; }
.hero-copy h1 { font-size: 42px; line-height: 1.08; letter-spacing: -1.8px;
                color: #111a49; font-weight: 900; margin: 0 0 10px; }
.hero-copy h1 span { background: linear-gradient(90deg, #3b59ec, #9a2eea);
                     -webkit-background-clip: text; color: transparent; }
.hero-copy h3 { font-size: 20px; color: #111a49; font-weight: 750; margin: 0 0 10px; }
.hero-copy p { font-size: 13px; color: #1e2a59; margin: 0; }
.hero-art { position: absolute; right: 0; top: 0; width: 50%; height: 100%; object-fit: cover; }

/* ---------- Page header ---------- */
.page-head { background: #ffffff; border: 1px solid #e0e6f8; border-radius: 17px;
             padding: 18px 22px; margin-bottom: 14px; }
.crumb { font-size: 11px; color: #7a84a6; font-weight: 600; letter-spacing: .3px; }
.page-head h2 { font-size: 24px; font-weight: 850; color: #101a49; margin: 4px 0 2px; }
.page-head p { font-size: 13px; color: #526084; margin: 0; }

/* ---------- Metric cards ---------- */
.metric { height: 105px; border-radius: 15px; border: 1px solid #dce3fa; padding: 13px 17px;
          display: flex; align-items: center; gap: 15px;
          transition: transform .2s ease, box-shadow .2s ease; }
.metric:hover { transform: translateY(-2px); box-shadow: 0 8px 18px rgba(16,26,69,.07); }
.metric.blue { background: linear-gradient(110deg, #f5f9ff, #e8f1ff); }
.metric.green { background: linear-gradient(110deg, #f1fffa, #e0f8f1); }
.metric.purple { background: linear-gradient(110deg, #fbf6ff, #f1e8ff); }
.metric.orange { background: linear-gradient(110deg, #fff9ef, #fff0dc); }
.metric-icon { font-size: 39px; }
.metric-value { font-size: 25px; font-weight: 900; color: #111a49; white-space: nowrap; }
.metric-label { font-size: 12px; color: #111a49; margin-top: 1px; }
.metric-trend { font-size: 11px; font-weight: 800; color: #159b69; margin-top: 5px; }

/* ---------- Panels, sections, cards ---------- */
.panel { background: #ffffff; border: 1px solid #e0e6f8; border-radius: 17px;
         padding: 16px 18px; margin-bottom: 8px; box-shadow: 0 2px 10px rgba(16,26,69,.04); }
.panel-head { display: flex; align-items: center; gap: 12px; }
.panel-icon { font-size: 26px; }
.panel-title { font-size: 17px; font-weight: 850; color: #101a49; }
.panel-sub { font-size: 12px; color: #526084; margin-left: 38px; margin-top: 2px; }
.section-gap { height: 12px; }
.section-title { font-size: 14px; font-weight: 800; color: #101a49; margin: 10px 2px 6px; }

div[data-testid="stForm"] {
    background: #ffffff; border: 1px solid #e0e6f8; border-radius: 17px;
    padding: 18px 20px; box-shadow: 0 2px 10px rgba(16,26,69,.04);
}
div[data-testid="stPlotlyChart"] {
    background: #ffffff; border: 1px solid #e0e6f8; border-radius: 17px;
    padding: 10px 12px 4px; margin-bottom: 14px;
}

/* ---------- Inputs and buttons ---------- */
div[data-testid="stNumberInput"] label p,
div[data-testid="stTextInput"] label p,
div[data-testid="stSelectbox"] label p,
div[data-testid="stNumberInput"] label,
div[data-testid="stTextInput"] label,
div[data-testid="stSelectbox"] label { color: #101a45 !important; font-weight: 600 !important; }
div[data-testid="stNumberInput"] input,
div[data-testid="stTextInput"] input { color: #101a45 !important; background: #fbfcff !important; }
div[data-testid="stCaptionContainer"] p { color: #526084 !important; }

.stButton > button, .stFormSubmitButton > button {
    height: 43px; border: 0; border-radius: 10px; color: white !important; font-weight: 800;
    background: linear-gradient(95deg, #a326ec, #0879ed); box-shadow: 0 5px 13px #7037dc35;
    transition: filter .2s ease, transform .15s ease;
}
.stButton > button:hover, .stFormSubmitButton > button:hover { border: 0; filter: brightness(1.06); }
.stFormSubmitButton > button:active { transform: scale(.98); }

/* ---------- Result card ---------- */
.result { background: linear-gradient(100deg, #e3f9f1, #e1f3ff); border: 1px solid #c5eee0;
          border-radius: 14px; padding: 14px 16px; margin-top: 12px; color: #087a56; }
.result-head { display: flex; align-items: center; gap: 8px; }
.result-head small { font-size: 11px; color: #3d6e67; }
.result strong { font-size: 18px; display: block; margin-top: 6px; }
.result-desc { font-size: 12px; color: #3d6e67; margin-top: 4px; }
.result-meta { font-size: 11px; color: #3d6e67; margin-top: 10px; padding-top: 8px;
               border-top: 1px dashed #b5e6d3; }

/* ---------- Empty state ---------- */
.empty { border: 1.5px dashed #c9d3f0; border-radius: 14px; padding: 18px; text-align: center;
         color: #6b7aa6; font-size: 12px; margin-top: 12px; background: #fbfcff; }

/* ---------- Recommendation cards ---------- */
.rec-card { background: #ffffff; border: 1px solid #dfe6fa; border-radius: 14px; padding: 14px;
            min-height: 104px; display: flex; flex-direction: column; justify-content: space-between;
            transition: transform .2s ease, box-shadow .2s ease; }
.rec-card:hover { transform: translateY(-3px); box-shadow: 0 8px 18px rgba(16,26,69,.08); }
.rec-rank { width: 26px; height: 26px; border-radius: 8px; color: #ffffff; font-weight: 800;
            font-size: 12px; display: inline-flex; align-items: center; justify-content: center;
            background: linear-gradient(100deg, #a326ec, #0879ed); }
.rec-name { font-size: 13px; font-weight: 700; color: #17234e; margin-top: 10px; line-height: 1.35; }

/* ---------- Insights ---------- */
.legend-row { display: flex; align-items: center; gap: 9px; font-size: 12px;
              color: #15204c; margin: 11px 0; }
.dot { width: 12px; height: 12px; border-radius: 50%; display: inline-block; flex-shrink: 0; }
.insights-box { background: linear-gradient(130deg, #f4eaff, #eee8ff); border: 1px solid #e3d7ff;
                border-radius: 14px; padding: 14px; margin-top: 4px; }
.insights-box h4 { font-size: 13px; color: #1a2051; margin: 0 0 10px; }
.insights-box p { font-size: 12px; color: #18244f; line-height: 1.45; margin: 8px 0; }
.insights-box b { color: #1da77f; margin-right: 5px; }

/* ---------- Animation ---------- */
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: none; }
}
.fade { animation: fadeUp .5s ease both; }
@media (prefers-reduced-motion: reduce) {
    * { animation: none !important; transition: none !important; }
}

/* ---------- Mobile ---------- */
@media (max-width: 768px) {
    .block-container { padding: 10px 12px; }
    .topbar { height: auto; flex-direction: column; align-items: stretch; gap: 10px; }
    .search-pill { width: 100%; box-sizing: border-box; }
    .topbar > div:last-child { justify-content: flex-start; flex-wrap: wrap; }
    .hero { height: auto; padding: 20px; }
    .hero-copy { width: 100%; padding: 0; }
    .hero-copy h1 { font-size: 30px; }
    .hero-copy h3 { font-size: 15px; }
    .hero-art { display: none; }
    .metric { height: auto; min-height: 96px; }
    .page-head h2 { font-size: 20px; }
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# ML
# ---------------------------------------------------------

def predict_segment(recency, frequency, monetary):
    raw = np.array([[recency, frequency, monetary]], dtype=float)
    scaled = seg["scaler"].transform(np.log1p(raw))
    cluster = int(seg["kmeans"].predict(scaled)[0])
    return cluster, seg["label_map"][cluster]


def find_product_key(name):
    if not name:
        return None
    key = clean_name(name)
    return key if key in rec["top5"] else None


# ---------------------------------------------------------
# Components
# ---------------------------------------------------------

def page_header(title, subtitle):
    st.markdown(
        f'<div class="page-head fade">'
        f'<div class="crumb">Shopper Spectrum / {html.escape(title)}</div>'
        f'<h2>{html.escape(title)}</h2>'
        f'<p>{html.escape(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )


def panel(icon, title, subtitle):
    st.markdown(
        f'<div class="panel fade"><div class="panel-head">'
        f'<span class="panel-icon">{icon}</span>'
        f'<span class="panel-title">{html.escape(title)}</span></div>'
        f'<div class="panel-sub">{html.escape(subtitle)}</div></div>',
        unsafe_allow_html=True,
    )


def section_title(text):
    st.markdown(f'<div class="section-title">{html.escape(text)}</div>', unsafe_allow_html=True)


def empty_state(text):
    st.markdown(f'<div class="empty">{html.escape(text)}</div>', unsafe_allow_html=True)


def metric_card(theme, icon, value, label, trend=""):
    trend_html = f'<div class="metric-trend">↑ {html.escape(trend)}</div>' if trend else ""
    st.markdown(
        f'<div class="metric {theme} fade"><div class="metric-icon">{icon}</div>'
        f'<div><div class="metric-value">{value}</div>'
        f'<div class="metric-label">{label}</div>{trend_html}</div></div>',
        unsafe_allow_html=True,
    )


def style_figure(fig, height):
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=36, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=CHART_FONT,
        hoverlabel=dict(bgcolor="#ffffff", font=dict(family="Inter", size=12, color="#101a45")),
        legend=dict(orientation="h", y=1.1, x=0, xanchor="left",
                    font=dict(size=12, color="#172044")),
    )
    fig.update_xaxes(showgrid=False, linecolor=CHART_GRID,
                     tickfont=dict(size=11, color="#526084"))
    fig.update_yaxes(gridcolor=CHART_GRID, zeroline=False,
                     tickfont=dict(size=11, color="#526084"))
    return fig


def sales_figure():
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=MONTHS, y=REVENUE_M, name="Revenue (£)", mode="lines+markers",
        line=dict(color="#1677ed", width=3, shape="spline"),
        marker=dict(size=7),
        fill="tozeroy", fillcolor="rgba(22,119,237,.10)",
        hovertemplate="%{x}<br>Revenue: £%{y:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=MONTHS, y=ORDERS_M, name="Orders", mode="lines+markers", yaxis="y2",
        line=dict(color="#a52eea", width=3, shape="spline"),
        marker=dict(size=7),
        hovertemplate="%{x}<br>Orders: %{y:,}<extra></extra>"))
    fig.update_layout(
        yaxis=dict(title="Revenue (£)", tickprefix="£", rangemode="tozero",
                   gridcolor=CHART_GRID, zeroline=False),
        yaxis2=dict(title="Orders", overlaying="y", side="right", showgrid=False,
                    zeroline=False, rangemode="tozero",
                    tickfont=dict(size=11, color="#526084")),
    )
    return style_figure(fig, height=260)


def donut_figure():
    fig = go.Figure(go.Pie(
        labels=SEGMENTS,
        values=[stats["segments"][s] for s in SEGMENTS],
        hole=0.66, sort=False, textinfo="none",
        marker=dict(colors=[SEG_COLORS[s] for s in SEGMENTS], line=dict(color="white", width=3)),
        hovertemplate="%{label}: %{value:,} customers<extra></extra>",
    ))
    fig.update_layout(
        height=200, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        annotations=[dict(
            text=f"<b>{len(SEGMENTS)}</b><br><span style='font-size:11px'>Segments</span>",
            x=0.5, y=0.5, showarrow=False, font=dict(size=24, color="#101a49"))],
    )
    return fig


def share_figure():
    fig = go.Figure(go.Bar(
        x=SEGMENTS,
        y=[SHARE[s] for s in SEGMENTS],
        marker=dict(color=[SEG_COLORS[s] for s in SEGMENTS], cornerradius=8),
        text=[f"{SHARE[s]:.1f}%" for s in SEGMENTS],
        textposition="outside",
        hovertemplate="%{x}: %{y:.1f}%<extra></extra>",
    ))
    fig.update_yaxes(title_text="Share of customers (%)",
                     range=[0, max(SHARE.values()) * 1.25])
    return style_figure(fig, height=260)


def legend_rows():
    for s in SEGMENTS:
        st.markdown(
            f'<div class="legend-row"><span class="dot" style="background:{SEG_COLORS[s]}"></span>'
            f'{s}<b style="margin-left:auto">{SHARE[s]:.1f}%</b></div>',
            unsafe_allow_html=True,
        )


def insights_box():
    hv_share = stats["hv_share"] * 100
    items = [
        f"High-Value customers total revenue ka <b>{hv_share:.1f}%</b> dete hain.",
        f"At-Risk customers: <b>{stats['segments']['At-Risk']:,}</b>. "
        "Retention campaign ka target yahi group hai.",
    ]
    if GROWTH_TXT:
        items.append(f"Revenue trend: <b>{html.escape(GROWTH_TXT)}</b>.")
    body = "".join(f"<p><b>✓</b>{i}</p>" for i in items)
    st.markdown(
        f'<div class="insights-box"><h4>✨ &nbsp; Key Insights</h4>{body}</div>',
        unsafe_allow_html=True,
    )


def result_card(label, cluster):
    color = SEG_COLORS.get(label, "#1687f8")
    share = SHARE.get(label, 0.0)
    st.markdown(
        f'<div class="result">'
        f'<div class="result-head"><span class="dot" style="background:{color}"></span>'
        f'<small>This customer belongs to</small></div>'
        f'<strong>{html.escape(str(label))} Customer</strong>'
        f'<div class="result-desc">{html.escape(SEG_DESC.get(label, ""))}</div>'
        f'<div class="result-meta">Ye segment dataset ke {share:.1f}% customers ka hai '
        f'(cluster {cluster})</div></div>',
        unsafe_allow_html=True,
    )


def segmentation_form(key_prefix):
    with st.form(f"{key_prefix}_segment"):
        c1, c2, c3 = st.columns(3)
        with c1:
            recency = st.number_input("Recency (days)", min_value=0, value=30,
                                      key=f"{key_prefix}_rec")
        with c2:
            frequency = st.number_input("Frequency", min_value=1, value=3,
                                        key=f"{key_prefix}_freq")
        with c3:
            monetary = st.number_input("Monetary (£)", min_value=0.0, value=500.0,
                                       step=10.0, key=f"{key_prefix}_mon")
        submitted = st.form_submit_button("✨ Predict Segment", use_container_width=True)

    if submitted:
        cluster, label = predict_segment(recency, frequency, monetary)
        result_card(label, cluster)
    else:
        empty_state("Recency, Frequency aur Monetary values daalo, phir Predict Segment dabao.")


def show_recommendations(product_name):
    key = find_product_key(product_name)
    if key is None:
        st.error("Product nahi mila. Dropdown se product dobara select karo.")
        return

    items = rec["top5"][key]
    if not items:
        st.info("Is product ke liye recommendation available nahi hai.")
        return

    section_title("Top 5 similar products")
    cols = st.columns(len(items), gap="small")
    for col, (rank, product) in zip(cols, enumerate(items, start=1)):
        col.markdown(
            f'<div class="rec-card"><span class="rec-rank">{rank}</span>'
            f'<div class="rec-name">{html.escape(product.title())}</div></div>',
            unsafe_allow_html=True,
        )


def recommendation_form(key_prefix):
    products = sorted(rec["top5"].keys())
    with st.form(f"{key_prefix}_recommend"):
        product_input = st.selectbox(
            "Product name",
            options=products,
            index=None,
            placeholder="Product ka naam type karke search karo",
            key=f"{key_prefix}_product",
        )
        submitted = st.form_submit_button(
            "✨ Predict Recommendations", use_container_width=True
        )

    if submitted:
        if product_input is None:
            st.warning("Pehle koi product select karo.")
        else:
            section_title(f"Products similar to: {product_input.title()}")
            show_recommendations(product_input)
    else:
        empty_state("Product select karo, phir Predict Recommendations dabao.")


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------

with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-logo">🛍️</div>
            <div class="brand-name">Shopper<br><span>Spectrum</span></div>
            <div class="brand-tag">Smarter Insights.<br>Better Shopping.</div>
        </div>
        <div class="side-sep"></div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        options=list(PAGES),
        format_func=lambda p: f"{PAGES[p]}   {p}",
        label_visibility="collapsed",
    )

    sidebar_img = asset_path("sidebar_bags")
    if sidebar_img:
        st.image(sidebar_img, use_container_width=True)

    st.markdown(
        """
        <div class="powered-side">⚡ &nbsp; Powered by<br>Machine Learning</div>
        <div class="version">v1.0.0 &nbsp; 💗</div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------
# Main content
# ---------------------------------------------------------

st.markdown(
    """
    <div class="topbar">
        <div class="search-pill">🔍 &nbsp; Search anything...</div>
        <div style="display:flex;align-items:center;gap:12px;">
            <div class="status-pill">🟢 &nbsp; Powered by Machine Learning 🚀</div>
            <div class="user-pill">●</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----- HOME -----
if page == "Home":
    hero_img = image_data_uri("hero_art")
    hero_img_html = f'<img class="hero-art" src="{hero_img}">' if hero_img else ""
    st.markdown(
        f"""
        <div class="hero fade">
            <div class="hero-copy">
                <h1>Welcome to<br><span>Shopper Spectrum</span></h1>
                <h3>Customer Segmentation and Product Recommendations</h3>
                <p>✨ &nbsp; Discover insights &nbsp; • &nbsp; Understand customers
                   &nbsp; • &nbsp; Recommend better</p>
            </div>
            {hero_img_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4, gap="small")
    with m1:
        metric_card("blue", "👥", f"{stats['customers']:,}", "Total Customers")
    with m2:
        metric_card("green", "💰", f"£{stats['revenue'] / 1e6:.2f}M", "Total Revenue", GROWTH_TXT)
    with m3:
        metric_card("purple", "🛒", f"{stats['orders']:,}", "Total Orders")
    with m4:
        metric_card("orange", "🟠", f"{len(SEGMENTS)} Segments", "Customer Groups")

    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)

    left, right = st.columns([1.03, 1], gap="small")
    with left:
        panel("📊", "Sales Overview",
              f"Monthly revenue and orders, {MONTHS[0]} to {MONTHS[-1]}")
        st.plotly_chart(sales_figure(), use_container_width=True,
                        config={"displayModeBar": False})
        st.caption(f"{MONTHS[-1]} ka data partial ho sakta hai, isliye us point ko kam samjho.")

    with right:
        panel("💡", "Customer Insights", "Share of customers in each segment")
        d1, d2 = st.columns(2)
        with d1:
            st.plotly_chart(donut_figure(), use_container_width=True,
                            config={"displayModeBar": False})
        with d2:
            legend_rows()
        insights_box()

# ----- CUSTOMER SEGMENTATION -----
elif page == "Customer Segmentation":
    page_header("Customer Segmentation",
                "Enter RFM values to predict a customer segment")
    segmentation_form("page")

# ----- PRODUCT RECOMMENDATION -----
elif page == "Product Recommendation":
    page_header("Product Recommendation",
                "Dropdown mein product search karke select karo, phir top 5 similar products pao")
    recommendation_form("page")

# ----- ANALYTICS -----
elif page == "Analytics & Insights":
    page_header("Analytics & Insights",
                "Segment share and monthly trend from the trained model and dataset")
    section_title("Segment share")
    st.plotly_chart(share_figure(), use_container_width=True,
                    config={"displayModeBar": False})
    section_title("Monthly revenue and orders")
    st.plotly_chart(sales_figure(), use_container_width=True,
                    config={"displayModeBar": False})

# ----- ABOUT -----
else:
    page_header("About Project", "Project overview and technology used")
    st.markdown(
        """
        <div class="panel fade">
            <p style="font-size:13px;color:#18244f;line-height:1.6;">
            Shopper Spectrum combines RFM customer segmentation using KMeans
            with item-based collaborative filtering for product recommendations.</p>
            <p style="font-size:13px;color:#18244f;line-height:1.6;">
            <b>Technology:</b> Python · Streamlit · NumPy · scikit-learn · Joblib · Plotly</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    '<div style="text-align:center;color:#9aa3bc;font-size:10px;padding:12px 0;">'
    'Shopper Spectrum · Smarter Insights. Better Shopping. · Powered by Machine Learning'
    '</div>',
    unsafe_allow_html=True,
)