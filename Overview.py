import streamlit as st

# Set the page configuration as the first Streamlit command
st.set_page_config(
    page_title="Product Rating System",
    page_icon="⭐",
    layout="wide"
)

# Main title of the application
st.title("⭐ Product Rating Prediction and Recommendation System")
st.markdown("### An AI-Powered Approach to Understanding Consumer Preferences")

st.divider()

# --- Problem Statement Section ---
st.header("1. Problem Statement")
st.write(
    """
    In the vast e-commerce landscape, consumers face an overwhelming number of choices, while businesses struggle to understand the key drivers behind product success. The core problem is **deciphering the relationship between product attributes (like price and category) and customer satisfaction (ratings and sentiment)**.
    
    This project aims to solve this by building a machine learning model to **predict product ratings** based on tangible features. Furthermore, it leverages these predictions to build a **hybrid recommendation system** that suggests relevant products to users.
    """
)
# 
st.divider()

# --- Applications Section ---
st.header("2. Real-World Applications")
col1, col2, col3 = st.columns(3)
with col1:
    st.subheader("Personalized Shopping")
    st.write("E-commerce platforms can offer customers tailored product suggestions based on their price range and preferred categories, enhancing user experience.")
with col2:
    st.subheader("Market Analysis")
    st.write("Businesses can analyze which product features are most predictive of high ratings to inform product development and marketing strategies.")
with col3:
    st.subheader("Dynamic Pricing")
    st.write("Models can help understand the relationship between MRP (Maximum Retail Price) and customer ratings, providing insights for pricing strategies.")

st.divider()

# --- Need for this Project ---
st.header("3. The Need for this Solution")
st.write(
    """
    Traditional recommendation systems often rely only on user history (collaborative filtering) or product similarity (content-based filtering). These approaches have limitations:
    - **Cold Start Problem:** They struggle to recommend new products with no rating history.
    - **Lack of Granularity:** They may not capture nuanced preferences related to price points or product sentiment.
    
    This project is necessary because it builds a **hybrid model** that can predict a rating for *any* product, even new ones, by using its inherent features. This leads to more robust recommendations, better business intelligence, and a more satisfying customer journey.
    """
)

st.divider()

# --- Ethics Section ---
st.header("4. Ethical Considerations")
st.warning(
    """
    **Algorithmic Bias:** The model could be biased if the training data is not representative. For example, if 'hair' products have historically lower ratings in the dataset, the model might unfairly predict lower ratings for new hair products. This is checked using fairness metrics.
    
    **Data Privacy:** The dataset contains product names and descriptions. While not personal user data, it's crucial to ensure that any proprietary business information is handled securely.
    
    **Transparency:** The use of explainability tools like SHAP and LIME is essential. Businesses and customers should have insight into *why* a certain rating was predicted or *why* a specific product was recommended to build trust in the system.
    """
)