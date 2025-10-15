import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import shap
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# Optional: LIME
try:
    from lime.lime_tabular import LimeTabularExplainer
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False
    st.warning("⚠️ LIME not installed. LIME explanations will be skipped.")

# ---------- CONFIG ----------
MODEL_PATH = "best_model.pkl"
SCALER_PATH = "scaler.pkl"

# ---------- Utility: Load Model Bundle Safely ----------
@st.cache_resource
def load_model_bundle(path):
    if not os.path.exists(path):
        st.error(f"❌ Model file not found: {path}")
        return None
    try:
        obj = joblib.load(path)
        if isinstance(obj, dict):
            st.success(f"✅ Loaded model bundle: {obj.get('model_name', 'Unknown')}")
            return obj
        else:
            st.success("Loaded model successfully")
            return {
                "model_name": type(obj).__name__,
                "estimator": obj,
                "features": ["MRP", "name_keyword_score", "Sentiment_encoded", "Category_encoded"]
            }
    except Exception as e:
        st.error(f"⚠️ Failed to load model: {e}")
        return None

# ---------- Load Model ----------
bundle = load_model_bundle(MODEL_PATH)
if bundle is None:
    st.stop()

model = bundle["estimator"]
feature_names = bundle["features"]

# ---------- Load Scaler ----------
scaler = None
if os.path.exists(SCALER_PATH):
    scaler = joblib.load(SCALER_PATH)
    st.success("✅ Scaler loaded successfully")
else:
    st.warning("⚠️ Scaler not found. Predictions will use raw inputs")

# ---------- Streamlit Page Setup ----------
st.set_page_config(page_title="Predictions & Explainability", page_icon="🔮", layout="wide")
st.title("🔮 Predictions, Insights, and Fairness")

# ---------- Input Section ----------
st.header("Predict a Product's Rating")
st.write("Fill in the product details below to predict its rating (1–5 scale).")

col1, col2 = st.columns(2)
with col1:
    product_name = st.text_input("🧴 Product Name", "Face Cream with Vitamin C")
    mrp = st.number_input("💰 MRP (₹)", min_value=0.0, step=10.0, value=599.0)
with col2:
    sentiment = st.selectbox("🗣️ Sentiment", ["Positive", "Neutral", "Negative"])
    category = st.radio("📦 Category", ["Face", "Hair", "Other"], horizontal=True)

# ---------- Feature Engineering ----------
sentiment_map = {"Negative": 0, "Neutral": 1, "Positive": 2}
category_map = {"Face": 0, "Hair": 1, "Other": 2}

sentiment_val = sentiment_map[sentiment]
category_val = category_map[category]
name_keyword_score = np.clip(len(product_name) / 100.0, 0, 1)

X_input = np.array([[mrp, name_keyword_score, sentiment_val, category_val]])

# ---------- Prediction ----------
if st.button("🎯 Predict Rating"):
    try:
        # Scale input if scaler available
        X_scaled = scaler.transform(X_input) if scaler else X_input
        prediction = model.predict(X_scaled)[0]
        predicted_rating = float(np.clip(prediction, 1, 5))

        st.success(f"⭐ Predicted Product Rating: **{predicted_rating:.2f} / 5**")
        st.subheader("🔢 Input Features")
        st.dataframe(pd.DataFrame(X_input, columns=feature_names))

        # ---------- SHAP Explanation ----------
        st.subheader("🔍 SHAP Explanation")
        try:
            explainer = shap.Explainer(model, X_scaled)
            shap_values = explainer(X_scaled)

            fig, ax = plt.subplots()
            shap.waterfall_plot(shap_values[0], max_display=5, show=False)
            st.pyplot(fig)
        except Exception as e:
            st.warning(f"SHAP explanation failed: {e}")

        # ---------- LIME Explanation ----------
        if LIME_AVAILABLE:
            st.subheader("🧠 LIME Explanation")
            try:
                rng = np.random.default_rng(42)
                noise = rng.normal(0, 0.1, size=(100, X_input.shape[1]))
                background = np.clip(X_input + noise, 0, None)

                lime_explainer = LimeTabularExplainer(
                    training_data=background,
                    feature_names=feature_names,
                    mode="regression"
                )

                def predict_fn(x):
                    x_scaled = scaler.transform(x) if scaler else x
                    return model.predict(x_scaled).flatten()

                exp = lime_explainer.explain_instance(
                    data_row=X_input[0],
                    predict_fn=predict_fn,
                    num_features=len(feature_names)
                )

                st.pyplot(exp.as_pyplot_figure())
            except Exception as e:
                st.warning(f"LIME explanation failed: {e}")

        # ---------- Fairness Section ----------
        st.header("⚖️ Model Fairness by Category")
        # For demonstration, use sample dataset (replace with real test/validation data)
        sample_data = pd.DataFrame({
            "MRP": [500, 800, 300, 1200, 700, 400],
            "name_keyword_score": [0.5, 0.7, 0.3, 0.9, 0.6, 0.4],
            "Sentiment_encoded": [2, 1, 0, 2, 1, 0],
            "Category_encoded": [0, 1, 2, 0, 1, 2],
            "true_rating": [4.5, 3.8, 2.9, 4.7, 3.5, 2.8]
        })

        X_sample = sample_data[feature_names].values
        X_sample_scaled = scaler.transform(X_sample) if scaler else X_sample
        y_true = sample_data["true_rating"].values
        y_pred = model.predict(X_sample_scaled)

        mse_per_category = sample_data.groupby("Category_encoded").apply(
            lambda df: mean_squared_error(df["true_rating"], y_pred[df.index])
        )
        category_names = {0: "Face", 1: "Hair", 2: "Other"}
        mse_per_category.index = mse_per_category.index.map(category_names)

        st.write("Mean Squared Error (MSE) by Product Category:")
        st.dataframe(mse_per_category.rename("MSE"))

    except Exception as e:
        st.error(f"Prediction failed: {e}")
