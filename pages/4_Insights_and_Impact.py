import streamlit as st

st.set_page_config(page_title="Insights & Impact", page_icon="💡", layout="wide")

st.title("💡 Key Insights and Business Impact")

st.header("What Insights Did We Gain?")
st.write(
    """
    Through our Exploratory Data Analysis (EDA) and model interpretation, we extracted several actionable insights about consumer behavior and product performance.
    """
)

st.info(
    """
    **Insight 1: Sentiment is the King of Ratings**
    - The EDA showed a **strong positive correlation (0.88)** between sentiment scores and product ratings. The SHAP analysis confirmed that `Sentiment` is by far the **most important feature** for predicting a high rating.
    """,
    icon="👑"
)

st.info(
    """
    **Insight 2: Price (MRP) has a Negative Impact**
    - Both the LIME and SHAP plots indicate that, holding all else constant, a higher `MRP` tends to slightly **decrease** the predicted rating. This suggests consumers may be more critical of expensive products.
    """,
    icon="💰"
)

st.info(
    """
    **Insight 3: Category Plays a Minor Role**
    - The model found that the product `Category` has a much smaller impact on the final rating compared to sentiment and price. This implies that customer satisfaction is driven more by the product's perceived value and quality rather than its type.
    """,
    icon="🧩"
)

st.divider()

st.header("How Does This Solve a Real-World Problem?")
st.write(
    """
    These insights directly address the initial problem statement by providing a data-driven way to understand and cater to customer preferences, leading to tangible business value.
    """
)

col1, col2, col3 = st.columns(3)
with col1:
    st.subheader("Enhanced Recommendation Engine")
    st.write(
        "By predicting ratings, the hybrid recommendation system (`ds_recommendation_system.py`) can suggest products that a user is likely to enjoy, even if the product is new. This solves the 'cold start' problem."
    )
with col2:
    st.subheader("Strategic Marketing Focus")
    st.write(
        "Knowing that sentiment is the key driver of high ratings, marketing teams can focus on campaigns that encourage positive reviews and customer feedback, directly boosting product perception and ratings."
    )
with col3:
    st.subheader("Data-Driven Product Development")
    st.write(
        "The insights help businesses understand what makes a product successful. They can prioritize features that lead to positive sentiment and adjust pricing strategies based on the model's findings to optimize customer satisfaction."
    )

st.divider()

st.success(
    """
    **Conclusion:** This project transforms raw product data into a strategic asset. The predictive model and the insights from it empower an e-commerce business to move beyond simple analytics towards a **predictive and personalized strategy** that enhances customer experience and drives sales.
    """
)