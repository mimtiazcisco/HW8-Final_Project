# MuhammadImtiaz_Final_Project.py

import streamlit as st
import pandas as pd
import time
import os
from dotenv import load_dotenv
from openai import OpenAI

# -------------------------------
# Load OpenAI API key from .env
# -------------------------------
load_dotenv()  # loads environment variables from .env file
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# -------------------------------
# Streamlit UI setup
# -------------------------------
st.set_page_config(page_title="AI Based Patient Monitor", layout="wide")
st.title("🏥 AI Based ICU Patient Monitor")

# -------------------------------
# Upload CSV
# -------------------------------
uploaded_file = st.file_uploader("Upload Patient CSV", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.subheader("📋 Last 10 Minutes of Data")
    st.dataframe(df.tail(10))

    # Prepare last 10 minutes as CSV string for LLM prompt
    latest_data = df.tail(10).to_csv(index=False)

    # Prompt for LLM
    prompt = f"""
You are an ICU clinical AI.
Analyze the following patient vitals and:

1. Diagnose current condition
2. Identify any abnormalities
3. Classify severity: Normal / Warning / Critical
4. Suggest immediate nursing actions
5. Suggest possible life-saving interventions

Patient data:
{latest_data}
"""

    # -------------------------------
    # Call LLM & measure latency
    # -------------------------------
    start_time = time.time()
    response = client.chat.completions.create(
        model="gpt-4.1",
        messages=[{"role": "user", "content": prompt}]
    )
    latency = time.time() - start_time
    output = response.choices[0].message.content
    tokens_used = response.usage.total_tokens

    # -------------------------------
    # Show AI diagnosis
    # -------------------------------
    st.subheader("🧠 AI Diagnosis")
    st.write(output)

    # -------------------------------
    # AI observability
    # -------------------------------
    st.subheader("📊 AI Observability")
    st.metric("Latency (sec)", round(latency, 2))
    st.metric("Tokens Used", tokens_used)

    # -------------------------------
    # Emergency alert if critical
    # -------------------------------
    if "Critical" in output or "cardiac arrest" in output.lower():
        st.error("🚨 EMERGENCY ALERT 🚨")
        st.markdown(
            "<h1 style='color:red; text-align:center;'>CODE BLUE - IMMEDIATE ACTION REQUIRED</h1>",
            unsafe_allow_html=True
        )
