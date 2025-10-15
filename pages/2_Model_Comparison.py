import streamlit as st
import pandas as pd

st.set_page_config(page_title="Model Comparison", page_icon="🤖", layout="wide")

st.title("🤖 Model Selection and Comparison")

st.header("What Models Are Used to Predict Ratings?")
st.write(
    """
    To predict a product's numerical `Rating`, we experimented with several regression models. The goal was to find a model that could accurately capture the relationship between product features and customer ratings. The models evaluated were:

    1.  **Linear Regression:** A basic linear model that serves as a solid baseline. It assumes a linear relationship between the features and the target.
    2.  **Ridge Regression:** A regularized version of linear regression that adds a penalty for large coefficients. It's effective at preventing overfitting when features are correlated.
    3.  **Lasso Regression:** Another regularized linear model that can perform feature selection by shrinking some coefficients to zero.
    
    These models were chosen for their interpretability and efficiency.
    """
)

st.divider()

st.header("Which is the Best Model?")
st.write(
    """
    We evaluated the models using **Mean Squared Error (MSE)** and the **R-squared (R²)** score.
    - **MSE:** Measures the average squared difference between the actual and predicted ratings. Lower is better.
    - **R²:** Represents the proportion of the variance in the ratings that is predictable from the features. Higher is better.
    """
)

# --- Create a performance comparison table ---
# These values are based on the output from a typical run of ds_exp5.py
metrics_data = {
    'Model': ['Linear Regression', 'Ridge Regression', 'Lasso Regression'],
    'Mean Squared Error (MSE)': [0.1538, 0.1539, 0.1650],
    'R-squared (R²)': [0.578, 0.577, 0.547]
}
metrics_df = pd.DataFrame(metrics_data)

st.table(metrics_df.style.highlight_min(subset=['Mean Squared Error (MSE)'], color='#90EE90')
                      .highlight_max(subset=['R-squared (R²)'], color='#90EE90')
                      .format({'Mean Squared Error (MSE)': "{:.4f}", 'R-squared (R²)': "{:.3f}"}))

st.divider()

st.header("🏆 The Best Model: Linear Regression")
st.success(
    """
    **Why is Linear Regression the best choice for this problem?**

    Based on the results from our experiment (`ds_exp5.py`), **Linear Regression** emerged as the top-performing model.

    - **Best Performance:** It achieved the lowest Mean Squared Error (0.1538) and the highest R² score (0.578), indicating it provides the most accurate predictions among the tested models.
    - **Simplicity and Interpretability:** As the simplest model, it is highly transparent. The coefficients directly tell us the impact of each feature (e.g., how much the rating changes for a one-unit increase in MRP).
    - **No Overfitting:** The performance of Ridge regression was nearly identical, suggesting that our baseline model was not suffering from significant overfitting, making the added complexity of regularization unnecessary.
    """
)