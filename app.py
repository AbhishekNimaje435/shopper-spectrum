import joblib
import numpy as np
import streamlit as st

st.set_page_config(page_title="Shopper Spectrum", layout="wide")


@st.cache_resource
def load_segment_model():
    return joblib.load("segment_model.pkl")


@st.cache_resource
def load_recommender():
    return joblib.load("recommender.pkl")


seg = load_segment_model()
rec = load_recommender()

page = st.sidebar.radio("Menu", ["Home", "Clustering", "Recommendation"])

if page == "Home":
    st.title("Shopper Spectrum")
    st.write(
        "Customer segmentation (RFM + KMeans) aur product recommendation "
        "(item-based collaborative filtering). Sidebar se page chuniye."
    )

elif page == "Clustering":
    st.title("Customer Segmentation")

    recency = st.number_input("Recency (days since last purchase)", min_value=0, value=30, step=1)
    frequency = st.number_input("Frequency (number of purchases)", min_value=1, value=3, step=1)
    monetary = st.number_input("Monetary (total spend)", min_value=0.0, value=500.0, step=10.0)

    if st.button("Predict Segment"):
        raw = np.array([[recency, frequency, monetary]], dtype=float)
        # Training ke time jaise hi: pehle log1p, phir scaler
        scaled = seg["scaler"].transform(np.log1p(raw))
        cluster = int(seg["kmeans"].predict(scaled)[0])
        label = seg["label_map"][cluster]
        st.success(f"This customer belongs to: {label}")

elif page == "Recommendation":
    st.title("Product Recommender")

    name = st.text_input("Enter Product Name", placeholder="e.g. GREEN VINTAGE SPOT BEAKER")

    if st.button("Recommend"):
        key = name.upper().strip()
        if not key:
            st.warning("Pehle product ka naam likho.")
        elif key not in rec["top5"]:
            st.error("Product nahi mila. Dataset mein naam capital letters mein hote hain, spelling check karo.")
        else:
            st.subheader("Recommended Products")
            for p in rec["top5"][key]:
                st.markdown(f"- {p}")