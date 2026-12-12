import joblib
import numpy as np
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Shopper Spectrum", layout="wide")

SEG_ORDER = ["High-Value", "Regular", "Occasional", "At-Risk"]
SEG_COLORS = {"High-Value": "#2563eb", "Regular": "#9333ea",
              "Occasional": "#f97316", "At-Risk": "#14b8a6"}
SEG_DESC = {"High-Value": "They spend more and bring high revenue.",
            "Regular": "Steady buyers, not premium.",
            "Occasional": "Buy now and then.",
            "At-Risk": "Haven't bought in a long time."}

CSS = """
<style>
.stApp {background:#f5f6fb;}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#0b0f2e 0%,#151b47 100%);}
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {color:#e5e7eb !important;}
.hero {background:linear-gradient(120deg,#ffffff 0%,#eef2ff 60%,#f5f3ff 100%);
       border:1px solid #e6e8f5;border-radius:20px;padding:26px 32px;margin-bottom:18px;}
.hero h1 {margin:4px 0;font-size:42px;color:#0b0f2e;font-weight:800;}
.hero .accent {color:#7c3aed;}
.hero .tag {color:#374151;margin-top:10px;}
.kpi {border-radius:16px;padding:18px 20px;border:1px solid #e5e7eb;margin-bottom:14px;}
.kpi .v {font-size:28px;font-weight:700;color:#0b0f2e;}
.kpi .l {color:#4b5563;font-size:14px;}
.result {background:#ecfdf5;border:1px solid #bbf7d0;border-radius:14px;padding:16px 20px;}
.product {background:#ffffff;border:1px solid #e6e8f5;border-radius:14px;padding:14px;
          text-align:center;font-size:14px;color:#111827;min-height:72px;
          display:flex;align-items:center;justify-content:center;}
.stButton > button[kind="primary"] {background:linear-gradient(90deg,#7c3aed,#2563eb);
          border:none;color:#ffffff;font-weight:600;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def load_seg():
    return joblib.load("segment_model.pkl")


@st.cache_resource
def load_rec():
    return joblib.load("recommender.pkl")


@st.cache_resource
def load_stats():
    return joblib.load("dashboard_stats.pkl")


seg, rec, stats = load_seg(), load_rec(), load_stats()


def hero():
    st.markdown(
        '<div class="hero">'
        '<div style="font-size:20px;color:#0b0f2e;font-weight:600;">Welcome to</div>'
        '<h1>Shopper <span class="accent">Spectrum</span></h1>'
        '<div style="font-size:18px;color:#0b0f2e;font-weight:600;">'
        'Customer Segmentation and Product Recommendations</div>'
        '<div class="tag">Discover insights &nbsp;•&nbsp; Understand customers'
        ' &nbsp;•&nbsp; Recommend better</div></div>',
        unsafe_allow_html=True)


def kpis():
    cols = st.columns(4)
    items = [
        ("#eef2ff", "#4f46e5", f"{stats['customers']:,}", "Total customers"),
        ("#ecfdf5", "#059669", f"£{stats['revenue'] / 1e6:.2f}M", "Total revenue"),
        ("#faf5ff", "#9333ea", f"{stats['orders']:,}", "Total orders"),
        ("#fff7ed", "#ea580c", "4 segments", "Customer groups"),
    ]
    for col, (bg, fg, val, lab) in zip(cols, items):
        col.markdown(
            f'<div class="kpi" style="background:{bg}">'
            f'<div class="l">{lab}</div>'
            f'<div class="v" style="color:{fg}">{val}</div></div>',
            unsafe_allow_html=True)


def sales_chart():
    with st.container(border=True):
        c1, c2 = st.columns([4, 1])
        c1.markdown("### Sales overview")
        period = c2.selectbox("Period", ["Last 6 months", "All months"],
                              label_visibility="collapsed")
        n = 6 if period.startswith("Last") else len(stats["months"])
        months = stats["months"][-n:]
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=months, y=stats["revenue_m"][-n:], name="Revenue",
            mode="lines+markers", line=dict(color="#2563eb", width=3),
            fill="tozeroy", fillcolor="rgba(37,99,235,0.08)"))
        fig.add_trace(go.Scatter(
            x=months, y=stats["orders_m"][-n:], name="Orders",
            mode="lines+markers", yaxis="y2", line=dict(color="#9333ea", width=3)))
        fig.update_layout(
            height=340, margin=dict(l=10, r=10, t=30, b=10),
            plot_bgcolor="white", paper_bgcolor="white",
            legend=dict(orientation="h", y=1.12, x=0.5, xanchor="center"),
            yaxis=dict(title="Revenue (£)", gridcolor="#eef0f6"),
            yaxis2=dict(title="Orders", overlaying="y", side="right", showgrid=False))
        st.plotly_chart(fig, use_container_width=True)


def segmentation():
    with st.container(border=True):
        st.markdown("### Customer segmentation")
        st.caption("Predict customer segment using RFM analysis")
        c1, c2, c3 = st.columns(3)
        recency = c1.number_input("Recency (days)", min_value=0, value=30, step=1)
        frequency = c2.number_input("Frequency", min_value=1, value=3, step=1)
        monetary = c3.number_input("Monetary (£)", min_value=0.0, value=500.0, step=10.0)
        if st.button("Predict Segment", type="primary", use_container_width=True):
            raw = np.array([[recency, frequency, monetary]], dtype=float)
            scaled = seg["scaler"].transform(np.log1p(raw))
            label = seg["label_map"][int(seg["kmeans"].predict(scaled)[0])]
            st.markdown(
                f'<div class="result"><div>This customer belongs to:</div>'
                f'<div style="font-size:22px;font-weight:700;color:#047857;">'
                f'{label} Customer</div>'
                f'<div style="color:#4b5563;">{SEG_DESC[label]}</div></div>',
                unsafe_allow_html=True)


def recommendation():
    with st.container(border=True):
        st.markdown("### Product recommendations")
        st.caption("Find similar products based on your choice")
        c1, c2 = st.columns([4, 1])
        name = c1.text_input("Product name", label_visibility="collapsed",
                             placeholder="Enter product name, e.g. GREEN VINTAGE SPOT BEAKER")
        go_btn = c2.button("Recommend", type="primary", use_container_width=True)
        if go_btn:
            key = name.upper().strip()
            if not key:
                st.warning("Pehle product ka naam likho.")
            elif key not in rec["top5"]:
                st.error("Product nahi mila. Spelling check karo.")
            else:
                st.markdown("**Top 5 recommendations**")
                cols = st.columns(5)
                for col, p in zip(cols, rec["top5"][key]):
                    col.markdown(f'<div class="product">{p.title()}</div>',
                                 unsafe_allow_html=True)


def insights():
    total = sum(stats["segments"].values())
    with st.container(border=True):
        st.markdown("### Customer insights")
        c1, c2 = st.columns(2)
        vals = [stats["segments"][s] for s in SEG_ORDER]
        fig = go.Figure(go.Pie(
            labels=SEG_ORDER, values=vals, hole=0.62, textinfo="none",
            marker=dict(colors=[SEG_COLORS[s] for s in SEG_ORDER])))
        fig.update_layout(
            height=280, margin=dict(l=0, r=0, t=10, b=10), showlegend=False,
            annotations=[dict(text="<b>4</b><br>Segments", showarrow=False,
                              font=dict(size=16))])
        c1.plotly_chart(fig, use_container_width=True)
        for s in SEG_ORDER:
            cnt = stats["segments"][s]
            c2.markdown(f"<span style='color:{SEG_COLORS[s]}'>●</span> {s} &nbsp; "
                        f"**{cnt / total * 100:.1f}%** ({cnt:,})",
                        unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("**Key insights**")
        st.markdown(
            f"- High-Value customers total revenue ka **{stats['hv_share'] * 100:.1f}%** dete hain.\n"
            f"- At-Risk customers: **{stats['segments']['At-Risk']:,}**. Retention campaign ka main target yahi group hai.\n"
            f"- Data 2022 se 2023 tak ka hai, aur last month partial hai.")


with st.sidebar:
    st.markdown(
        '<div style="text-align:center;margin-bottom:10px;">'
        '<div style="font-size:24px;font-weight:800;color:#ffffff;">Shopper</div>'
        '<div style="font-size:24px;font-weight:800;color:#c084fc;">Spectrum</div>'
        '<div style="font-size:13px;color:#94a3b8;margin-top:6px;">'
        'Smarter insights.<br>Better shopping.</div></div>',
        unsafe_allow_html=True)
    page = st.radio("Menu", ["Home", "Customer Segmentation", "Product Recommendation",
                             "Analytics & Insights", "About Project"],
                    label_visibility="collapsed")

if page == "Home":
    hero()
    kpis()
    left, right = st.columns([3, 2])
    with left:
        sales_chart()
    with right:
        segmentation()
    left, right = st.columns([3, 2])
    with left:
        recommendation()
    with right:
        insights()
elif page == "Customer Segmentation":
    segmentation()
elif page == "Product Recommendation":
    recommendation()
elif page == "Analytics & Insights":
    kpis()
    sales_chart()
    insights()
else:
    st.title("About Project")
    st.write("Online retail data par RFM customer segmentation (KMeans) aur "
             "item-based collaborative filtering recommendation.")