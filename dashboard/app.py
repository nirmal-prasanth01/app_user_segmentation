# ==============================
# App User Segmentation Dashboard
# ==============================

import streamlit as st
import pandas as pd
import joblib

# ------------------------------
# Page config
# ------------------------------
st.set_page_config(
    page_title="User Segmentation App",
    layout="wide"
)

st.title("📊 App User Behavior Segmentation")
st.write("Upload a feature-engineered CSV file to segment users using the trained K-Means model.")


# ------------------------------
# Load model + scaler
# ------------------------------
try:
    model = joblib.load("models/kmeans.pkl")
    scaler = joblib.load("models/scaler.pkl")
except:
    st.error("❌ Model or scaler not found. Check models folder path.")
    st.stop()


# ------------------------------
# File upload
# ------------------------------
uploaded_file = st.file_uploader(
    "Upload your feature_engineered_data.csv",
    type=["csv"]
)


# ------------------------------
# Main logic
# ------------------------------
if uploaded_file:

    df = pd.read_csv(uploaded_file)

    st.subheader("🔍 Data Preview")
    st.dataframe(df.head())


    # --------------------------
    # Scaling
    # --------------------------
    try:
        X_scaled = scaler.transform(df)
    except:
        st.error("❌ Scaling failed. Make sure uploaded CSV has SAME columns used for training.")
        st.stop()


    # --------------------------
    # Prediction
    # --------------------------
    clusters = model.predict(X_scaled)

    df["cluster"] = clusters


    # --------------------------
    # Map labels
    # --------------------------
    cluster_names = {
        0: "Low Engagement",
        1: "Medium Engagement",
        2: "High Engagement"
    }

    df["segment"] = df["cluster"].map(cluster_names)


    # --------------------------
    # Show results
    # --------------------------
    st.subheader("✅ Segmented Data")
    st.dataframe(df.head())


    # --------------------------
    # Segment distribution
    # --------------------------
    st.subheader("📈 Segment Distribution")
    st.bar_chart(df["segment"].value_counts())


    # --------------------------
    # Download button
    # --------------------------
    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇ Download Segmented CSV",
        data=csv,
        file_name="segmented_users.csv",
        mime="text/csv"
    )