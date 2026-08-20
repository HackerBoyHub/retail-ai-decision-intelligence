import streamlit as st
import networkx as nx
import ollama
import chromadb
import pandas as pd
from transformers import pipeline
# ==========================================
# CHROMADB
# ==========================================

client = chromadb.PersistentClient(
    path="C:\\Users\\ISMAIL\\Videos\\COE"
)

collection = client.get_or_create_collection(
    name="amazon_reviews"
)
# ==========================================
# SALES DATA
# ==========================================

sales_data = pd.read_csv(
    r"C:\Users\ISMAIL\Videos\COE\sales_train_evaluation.csv"
)

# The orders file contains 3+ million rows, so do not load it
# at Streamlit startup. Load it only if an orders-based feature needs it.
@st.cache_data
def load_orders_data():
    return pd.read_csv(
        r"C:\Users\ISMAIL\Videos\COE\orders.csv"
    )
# ==========================================
# SALES SUMMARY
# ==========================================

# M5 sales dataset contains item/product information
# and daily sales columns (d_1, d_2, ...)

day_columns = [
    col for col in sales_data.columns
    if str(col).startswith("d_")
]

if not day_columns:
    raise ValueError(
        "sales_train_evaluation.csv does not contain daily sales columns "
        "such as d_1, d_2, d_3, ..."
    )

# Total historical sales for each item
sales_data["total_sales"] = sales_data[day_columns].sum(axis=1)
# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Retail AI Intelligence",
    page_icon="🛒",
    layout="wide"
)


# ==========================================
# CUSTOM UI / CSS
# ==========================================

st.markdown("""
<style>

    /* ---------- MAIN BACKGROUND ---------- */

    .stApp {
        background-color: #0b0f14;
        color: #e8edf2;
    }

    .main {
        background-color: #0b0f14;
    }

    /* ---------- SIDEBAR ---------- */

    section[data-testid="stSidebar"] {
        background-color: #10151c;
        border-right: 1px solid #252c35;
    }

    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p {
        color: #dce3ea;
    }

    /* ---------- HEADINGS ---------- */

    h1 {
        color: #f5f7fa !important;
        font-size: 28px !important;
        font-weight: 700 !important;
    }

    h2, h3 {
        color: #e8edf2 !important;
    }

    /* ---------- METRIC CARDS ---------- */

    div[data-testid="metric-container"] {
        background-color: #151b23;
        border: 1px solid #29313b;
        border-radius: 12px;
        padding: 18px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.25);
    }

    div[data-testid="stMetricLabel"] {
        color: #8995a3 !important;
        font-size: 13px;
    }

    div[data-testid="stMetricValue"] {
        color: #f1f5f9 !important;
        font-size: 27px;
        font-weight: 700;
    }

    /* ---------- CARDS ---------- */

    .dashboard-card {
        background-color: #121820;
        border: 1px solid #29313b;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 15px;
    }

    .card-title {
        font-size: 15px;
        color: #cbd5df;
        font-weight: 600;
        margin-bottom: 10px;
    }

    .small-text {
        color: #7f8a97;
        font-size: 12px;
    }

    /* ---------- POSITIVE ---------- */

    .positive {
        color: #65d98b;
        font-weight: 600;
    }

    .negative {
        color: #ff7777;
        font-weight: 600;
    }

    .warning {
        color: #f5c451;
        font-weight: 600;
    }

    /* ---------- RECOMMENDATION ---------- */

    .recommendation {
        background-color: #151c24;
        border-left: 4px solid #f2a65a;
        border-radius: 8px;
        padding: 14px;
        margin-bottom: 10px;
    }

    /* ---------- TABLE ---------- */

    .sku-table {
        width: 100%;
        border-collapse: collapse;
        color: #dce3ea;
        font-size: 13px;
    }

    .sku-table th {
        color: #7f8a97;
        text-align: left;
        padding: 10px;
        border-bottom: 1px solid #303944;
    }

    .sku-table td {
        padding: 12px 10px;
        border-bottom: 1px solid #202832;
    }

    /* ---------- BUTTON ---------- */

    .stButton > button {
        background-color: #e8903f;
        color: white;
        border: none;
        border-radius: 7px;
        padding: 8px 20px;
        font-weight: 600;
    }

    .stButton > button:hover {
        background-color: #f0a052;
        color: white;
    }

    /* ---------- INPUT ---------- */

    textarea, input {
        background-color: #151b23 !important;
        color: white !important;
        border: 1px solid #303944 !important;
    }

</style>
""", unsafe_allow_html=True)


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown(
        "<h2>🛒 Panda Retail</h2>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='color:#788492;'>Demand Forecasting</p>",
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown("### 📊 Dashboard")
    st.markdown("📈 Demand Forecast")
    st.markdown("🔗 Knowledge Graph")
    st.markdown("💬 Customer Insights")
    st.markdown("📦 Inventory")
    st.markdown("🏪 Stores")
    st.markdown("🤖 AI Recommendations")

    st.markdown("---")

    st.markdown(
        """
        <div class="dashboard-card">
        <b>Retail Intelligence</b><br>
        <span class="small-text">
        AI-powered demand forecasting and business decision support.
        </span>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# TOP HEADER
# ==========================================

header_col1, header_col2 = st.columns([7, 2])

with header_col1:

    st.markdown(
        "<h1>Demand Forecasting</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<span class='small-text'>AI-powered retail demand intelligence</span>",
        unsafe_allow_html=True
    )

with header_col2:

    st.markdown(
        """
        <div style="
        text-align:right;
        color:#7f8a97;
        padding-top:15px;">
        Last updated<br>
        <b style="color:#dce3ea;">Today, 08:45 AM</b>
        </div>
        """,
        unsafe_allow_html=True
    )


st.markdown("<br>", unsafe_allow_html=True)


# ==========================================
# KPI CARDS
# ==========================================

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Total Sales",
        "₹1.25M",
        "-38%"
    )

with col2:
    st.metric(
        "Forecast Accuracy",
        "94%",
        "6%"
    )

with col3:
    st.metric(
        "Total Stock",
        "12,450",
        "-22%"
    )

with col4:
    st.metric(
        "Low Stock Items",
        "32",
        "-8"
    )


st.markdown("<br>", unsafe_allow_html=True)


# ==========================================
# FORECAST + STORE LEVEL SECTION
# ==========================================

forecast_col, store_col = st.columns([2, 1])

with forecast_col:

    st.markdown(
        """
        <div class="dashboard-card">
        <div class="card-title">
        📈 12-Week SKU Forecast
        </div>
        <div class="small-text">
        Forecasted demand vs actual demand
        </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Forecast data
    forecast_data = {
        "Week 1": 520,
        "Week 2": 560,
        "Week 3": 610,
        "Week 4": 590,
        "Week 5": 680,
        "Week 6": 720,
        "Week 7": 690,
        "Week 8": 760,
        "Week 9": 740,
        "Week 10": 810,
        "Week 11": 850,
        "Week 12": 890
    }

    st.line_chart(
        forecast_data,
        height=300
    )


with store_col:

    st.markdown(
        """
        <div class="dashboard-card">
        <div class="card-title">
        🗺️ Store-Level Forecast Heatmap
        </div>
        <div class="small-text">
        Forecasted demand across stores
        </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Simple store representation
    st.markdown(
        """
        <div style="
        height:300px;
        background:#151c24;
        border-radius:10px;
        padding:25px;
        text-align:center;
        ">

        <div style="font-size:50px;">🗺️</div>

        <p style="color:#7f8a97;">
        Store Demand Distribution
        </p>

        <p class="positive">
        🟢 High Demand
        </p>

        <p class="warning">
        🟡 Medium Demand
        </p>

        <p style="color:#777;">
        🔴 Low Demand
        </p>

        <hr style="border-color:#303944;">

        <b>24 Stores Analysed</b>

        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# SKU TABLE + RECOMMENDATIONS
# ==========================================

table_col, recommendation_col = st.columns([2, 1])


with table_col:

    st.markdown(
        """
        <div class="dashboard-card">
        <div class="card-title">
        📦 Top SKUs — Forecast vs Actual
        </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <table class="sku-table">

        <tr>
            <th>SKU</th>
            <th>Category</th>
            <th>Forecast</th>
            <th>Actual</th>
            <th>Variance</th>
        </tr>

        <tr>
            <td>LAPTOP-001</td>
            <td>Electronics</td>
            <td>950</td>
            <td>920</td>
            <td class="positive">+3.2%</td>
        </tr>

        <tr>
            <td>PHONE-102</td>
            <td>Electronics</td>
            <td>780</td>
            <td>820</td>
            <td class="negative">-4.9%</td>
        </tr>

        <tr>
            <td>HEAD-203</td>
            <td>Accessories</td>
            <td>610</td>
            <td>590</td>
            <td class="positive">+3.4%</td>
        </tr>

        <tr>
            <td>TV-304</td>
            <td>Electronics</td>
            <td>450</td>
            <td>470</td>
            <td class="negative">-4.3%</td>
        </tr>

        <tr>
            <td>WATCH-405</td>
            <td>Wearables</td>
            <td>320</td>
            <td>310</td>
            <td class="positive">+3.2%</td>
        </tr>

        </table>
        """,
        unsafe_allow_html=True
    )


with recommendation_col:

    st.markdown(
        """
        <div class="dashboard-card">
        <div class="card-title">
        🤖 AI-Powered Agent Suggestions
        </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="recommendation">
        <b>⚠️ Increase Laptop Inventory</b>
        <br>
        <span class="small-text">
        Forecast indicates higher demand next week.
        </span>
        <br><br>
        <span class="positive">+120 Units</span>
        </div>

        <div class="recommendation">
        <b>📦 Reorder Accessories</b>
        <br>
        <span class="small-text">
        Current inventory is below expected demand.
        </span>
        <br><br>
        <span class="warning">+80 Units</span>
        </div>

        <div class="recommendation">
        <b>💰 Optimize Pricing</b>
        <br>
        <span class="small-text">
        Demand elasticity suggests a pricing opportunity.
        </span>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# SENTIMENT ANALYSIS
# ==========================================

st.markdown("<br>", unsafe_allow_html=True)

st.subheader("💬 Customer Sentiment")

@st.cache_resource
def load_classifier():
    return pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english"
    )

classifier = load_classifier()

review = st.text_area(
    "Enter a customer review:",
    "This protein powder tastes amazing."
)

if st.button("Analyze Review"):

    result = classifier(review)

    label = result[0]["label"]
    score = result[0]["score"]

    st.write("Review:")
    st.write(review)

    st.metric(
        "Sentiment",
        label
    )

    st.write(
        f"Confidence: {score:.2%}"
    )


# ==========================================
# KNOWLEDGE GRAPH
# ==========================================

# ==========================================
# KNOWLEDGE GRAPH
# ==========================================

st.subheader("🔗 Knowledge Graph")

G = nx.Graph()

# Products
G.add_node("Laptop", type="Product")
G.add_node("Mobile", type="Product")
G.add_node("TV", type="Product")
G.add_node("Headphones", type="Product")
G.add_node("Smartwatch", type="Product")

# Categories
G.add_node("Electronics", type="Category")
G.add_node("Accessories", type="Category")

# Customer
G.add_node("Customer_101", type="Customer")


# Product → Category
G.add_edge(
    "Laptop",
    "Electronics",
    relation="BELONGS_TO"
)

G.add_edge(
    "Mobile",
    "Electronics",
    relation="BELONGS_TO"
)

G.add_edge(
    "TV",
    "Electronics",
    relation="BELONGS_TO"
)

G.add_edge(
    "Headphones",
    "Accessories",
    relation="BELONGS_TO"
)

G.add_edge(
    "Smartwatch",
    "Accessories",
    relation="BELONGS_TO"
)


# Customer → Product
G.add_edge(
    "Customer_101",
    "Laptop",
    relation="PURCHASED"
)


st.write("Graph Nodes:")

for node in list(G.nodes()):
    st.write(node)


st.write("Graph Relationships:")

for source, target, data in G.edges(data=True):

    st.write(
        f"{source} → {data['relation']} → {target}"
    )

# ==========================================
# AI CHATBOT
# ==========================================

st.subheader("🤖 Ask Retail AI")

query = st.text_input(
    "Ask a question about your retail data:"
)


if st.button("Ask AI"):

    if query:

        # ==========================================
        # RETRIEVE FROM CHROMADB
        # ==========================================

        results = collection.query(
            query_texts=[query],
            n_results=5
        )

        retrieved_reviews = results["documents"][0]

        # ==========================================
        # SALES INFORMATION
        # ==========================================

        sales_context = ""

        # Daily sales columns
        day_columns = [
            col for col in sales_data.columns
            if str(col).startswith("d_")
        ]

        if not day_columns:
            st.error(
                "No daily sales columns (d_1, d_2, ...) "
                "were found in sales_train_evaluation.csv."
            )
        else:
            # Latest available sales day
            latest_day = day_columns[-1]

            # Latest sales for each item
            sales_data["latest_sales"] = sales_data[latest_day]

            # ==========================================
            # TOP PRODUCTS BY TOTAL SALES
            # ==========================================

            top_total_sales = (
                sales_data[
                    ["item_id", "dept_id", "cat_id", "total_sales"]
                ]
                .sort_values(
                    "total_sales",
                    ascending=False
                )
                .head(10)
            )

            sales_context += "\nTOP PRODUCTS BY TOTAL SALES:\n"

            for _, row in top_total_sales.iterrows():

                sales_context += (
                    f"Item: {row['item_id']} | "
                    f"Department: {row['dept_id']} | "
                    f"Category: {row['cat_id']} | "
                    f"Total Historical Sales: "
                    f"{row['total_sales']}\n"
                )

            # ==========================================
            # TOP PRODUCTS BY LATEST SALES
            # ==========================================

            top_latest_sales = (
                sales_data[
                    ["item_id", "dept_id", "cat_id", "latest_sales"]
                ]
                .sort_values(
                    "latest_sales",
                    ascending=False
                )
                .head(10)
            )

            sales_context += (
                f"\nLATEST AVAILABLE SALES ({latest_day}):\n"
            )

            for _, row in top_latest_sales.iterrows():

                sales_context += (
                    f"Item: {row['item_id']} | "
                    f"Department: {row['dept_id']} | "
                    f"Category: {row['cat_id']} | "
                    f"Latest Sales: {row['latest_sales']}\n"
                )

        # ==========================================
        # BUILD CONTEXT
        # ==========================================

        context = "Relevant customer reviews:\n\n"

        for review_text in retrieved_reviews:
            context += review_text + "\n\n"

        # ==========================================
        # KNOWLEDGE GRAPH
        # ==========================================

        context += "Knowledge Graph relationships:\n"

        for source, target, data in G.edges(data=True):

            context += (
                f"{source} -> "
                f"{data['relation']} -> "
                f"{target}\n"
            )

        # Add sales information once
        context += sales_context

        # ==========================================
        # ASK OLLAMA
        # ==========================================

        response = ollama.chat(
            model="llama3.2:3b",
            messages=[
                {
                    "role": "user",
                    "content": f"""
You are a retail business intelligence assistant.

User Question:
{query}

Retail Context:
{context}

Instructions:

1. Answer the user's actual question.

2. For questions asking about CURRENT, LATEST,
   or TODAY'S sales, use the LATEST AVAILABLE SALES
   section.

3. For questions asking about TOTAL, OVERALL,
   or HISTORICAL sales, use the TOTAL HISTORICAL SALES
   section.

4. For questions asking which product has the
   highest sales, use the appropriate sales measure
   based on the user's wording.

5. Do not treat Total Historical Sales as current sales.

6. Do not use customer reviews to answer a numerical
   sales question unless the user specifically asks
   about reviews or customer feedback.

7. Do not assume the question is about laptops.

8. Do not invent sales numbers.

9. If the requested information is not available,
   clearly say that the data is not available.

Give:

Clear Answer:
Business Insight:
Recommendation:
"""
                }
            ]
        )

        # ==========================================
        # DISPLAY ANSWER
        # ==========================================

        st.write("### AI Answer")

        st.write(
            response["message"]["content"]
        )

    else:

        st.warning(
            "Please enter a question."
        )