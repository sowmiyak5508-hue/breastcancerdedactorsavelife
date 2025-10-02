import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# -----------------------------
# Load Dataset
# -----------------------------
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# -----------------------------
# Train Model
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# -----------------------------
# Streamlit App
# -----------------------------
st.set_page_config(page_title="Breast Cancer Detection", layout="wide")
st.title("🎗 Breast Cancer Detection App")

# -----------------------------
# User Input for Prediction
# -----------------------------
st.subheader("Enter Tumor Features for Prediction")
user_input = []
features_to_use = X.columns[:5]  # Use first 5 features
for feature in features_to_use:
    value = st.number_input(f"{feature}", min_value=0.0, max_value=50.0, value=0.0)
    user_input.append(value)

if st.button("Predict"):
    # Pad remaining features with mean values
    remaining = X.mean()[5:].tolist()
    full_input = user_input + remaining
    prediction = model.predict([full_input])
    outcome = "Benign" if prediction[0] == 1 else "Malignant"
    st.subheader(f"🔮 Prediction: *{outcome}*")

    # -----------------------------
    # Interactive Bar Graph with Plotly
    # -----------------------------
    color = 'green' if outcome == "Benign" else 'red'

    fig = go.Figure(data=[go.Bar(
        x=features_to_use,
        y=user_input,
        text=[f'{v:.2f}' for v in user_input],
        textposition='auto',
        marker_color=color
    )])

    fig.update_layout(
        title=f"Patient Features - Prediction: {outcome}",
        xaxis_title="Features",
        yaxis_title="Values",
        template="plotly_white"
    )

    st.plotly_chart(fig, use_container_width=True)


import streamlit as st
import base64
import os

# --- Set background using local image ---
def set_bg_local(image_file):
    if os.path.exists(image_file):
        with open(image_file, "rb") as f:
            encoded = base64.b64encode(f.read()).decode()
        st.markdown(
            f"""
            <style>
            /* Background image */
            .stApp {{
                background-image: url("data:image/jpg;base64,{encoded}");
                background-size: cover;
                background-repeat: no-repeat;
                background-attachment: fixed;
            }}
            /* Overlay for readability */
            .stApp::before {{
                content: "";
                position: absolute;
                top: 0; left: 0; width: 100%; height: 100%;
                background-color: rgba(255,255,255,0.4);
                z-index: -1;
            }}
            /* Card effect for main content */
            .css-1d391kg, .css-18e3th9 {{
                background: rgba(255, 255, 255, 0.85);
                padding: 20px;
                border-radius: 15px;
            }}
            </style>
            """,
            unsafe_allow_html=True
        )
    else:
        st.warning(f"Background image '{image_file}' not found!")

# Call the function with your local image
set_bg_local("background1.jpg")



import streamlit as st
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# -----------------------------
# Load dataset and train model
# -----------------------------
data = load_breast_cancer()
X = data.data[:, :5]  # using first 5 features
y = data.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier()
model.fit(X_train, y_train)

# -----------------------------
# Streamlit inputs
# -----------------------------
st.title("Breast Cancer Detector (5 Features)")

radius = st.number_input("Mean Radius", min_value=0.0, value=14.0)
texture = st.number_input("Mean Texture", min_value=0.0, value=20.0)
perimeter = st.number_input("Mean Perimeter", min_value=0.0, value=90.0)
area = st.number_input("Mean Area", min_value=0.0, value=600.0)
smoothness = st.number_input("Mean Smoothness", min_value=0.0, value=0.1)

input_data = np.array([[radius, texture, perimeter, area, smoothness]])

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict"):
    prediction = model.predict(input_data)
    if prediction[0] == 0:
        st.success("Malignant (Cancerous)")
    else:
        st.success("Benign (Non-cancerous)")  