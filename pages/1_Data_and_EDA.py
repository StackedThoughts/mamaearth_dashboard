import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(page_title="Data & EDA", page_icon="📊", layout="wide")

st.title("📊 Data Collection and Exploratory Data Analysis (EDA)")

st.header("How and What Data is Collected?")
st.write(
    """
    The dataset for this project is a collection of product information, likely scraped from an e-commerce website. It contains various attributes for each product. The key features used for our analysis and modeling include:

    - **`Product Name`**: The name of the product.
    - **`MRP`**: Maximum Retail Price of the product.
    - **`Rating`**: The customer rating, which is our primary target variable for prediction.
    - **`Sentiment`**: A sentiment score (e.g., -1 for Negative, 0 for Neutral, 1 for Positive) derived from product reviews.
    - **`Category`**: The product category (e.g., face, hair, other).
    """
)

# Load data
@st.cache_data
def load_data(path):
    try:
        df = pd.read_csv(path)
        return df
    except FileNotFoundError:
        return None

df = load_data("dataframe_with_category_modified.csv")

if df is not None:
    st.subheader("Sample of the Dataset")
    st.dataframe(df.head())

    st.divider()
    st.header("Exploratory Data Analysis (EDA) Insights")
    st.write("From our initial analysis (`ds_(exp_3).py`), we uncovered several key patterns in the data.")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Distribution of Sentiments")
        sentiment_counts = df['Sentiment'].value_counts().reset_index()
        sentiment_counts.columns = ['Sentiment', 'Count']
        
        fig1, ax1 = plt.subplots()
        ax1.bar(sentiment_counts['Sentiment'], sentiment_counts['Count'], color='mediumseagreen')
        ax1.set_title("Class Balance of Sentiments")
        ax1.set_xlabel("Sentiment")
        ax1.set_ylabel("Count")
        st.pyplot(fig1)
        st.write("The chart shows a significant number of products have a positive sentiment (1), followed by neutral (0) and negative (-1).")

    with col2:
        st.subheader("Distribution of Product Ratings")
        fig2, ax2 = plt.subplots()
        ax2.hist(df['Rating'].dropna(), bins=15, color='skyblue', edgecolor='black', alpha=0.8)
        ax2.set_title("Product Rating Distribution")
        ax2.set_xlabel("Rating")
        ax2.set_ylabel("Frequency")
        st.pyplot(fig2)
        st.write("Product ratings are heavily skewed towards the higher end, with most products rated between 4 and 5. This indicates overall high customer satisfaction in the dataset.")

    st.divider()

    st.subheader("Feature Correlation Heatmap (Matplotlib Version)")
    st.write("We examined the relationships between the numerical features to understand their influence on each other.")
    
    # Preprocess for correlation
    numerical_df = df.copy()
    if 'Sentiment' in numerical_df.columns:
        if numerical_df['Sentiment'].dtype == object:
            mapping = {k: i for i, k in enumerate(sorted(numerical_df['Sentiment'].unique()))}
            numerical_df['Sentiment_encoded'] = numerical_df['Sentiment'].map(mapping)
        else:
            numerical_df['Sentiment_encoded'] = numerical_df['Sentiment'].astype(int)
    else:
        numerical_df['Sentiment_encoded'] = 0

    if 'name_keyword_score' not in numerical_df.columns:
        numerical_df['name_keyword_score'] = 0.0

    corr_cols = ['Rating', 'MRP', 'name_keyword_score', 'Sentiment_encoded']
    correlation_matrix = numerical_df[corr_cols].corr()

    fig3, ax3 = plt.subplots(figsize=(8, 6))
    im = ax3.imshow(correlation_matrix, cmap='coolwarm', vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax3)
    ax3.set_xticks(range(len(corr_cols)))
    ax3.set_yticks(range(len(corr_cols)))
    ax3.set_xticklabels(corr_cols)
    ax3.set_yticklabels(corr_cols)
    plt.setp(ax3.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Annotate correlation values
    for i in range(len(corr_cols)):
        for j in range(len(corr_cols)):
            ax3.text(j, i, f"{correlation_matrix.iloc[i, j]:.2f}", ha="center", va="center", color="black")

    ax3.set_title('Feature Correlation Heatmap')
    st.pyplot(fig3)
    st.markdown("**Key Finding**: There is a very strong positive correlation (**~0.88**) between `Sentiment` and `Rating`. This confirms our intuition that positive reviews are strongly linked to high product ratings.")

else:
    st.error("Dataset file `dataframe_with_category_modified.csv` not found. Please place it in the root directory.")
