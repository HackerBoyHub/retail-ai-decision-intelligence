import streamlit as st
import networkx as nx
import ollama
import chromadb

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
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Retail AI Intelligence",
    page_icon="🛒",
    layout="wide"
)


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown(
        "<h2>🛒 Panda Retail</h2>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p>Demand Forecasting</p>",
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
        <div>
        <b>Retail Intelligence</b><br>
        AI-powered demand forecasting and business decision support.
        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# TOP HEADER
# ==========================================

header_col1, header_col2 = st.columns([7, 2])

with header_col1:

    st.title("Demand Forecasting")

    st.write(
        "AI-powered retail demand intelligence"
    )


with header_col2:

    st.write(
        "Last updated"
    )

    st.write(
        "Today, 08:45 AM"
    )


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


# ==========================================
# FORECAST + STORE LEVEL SECTION
# ==========================================

forecast_col, store_col = st.columns([2, 1])


with forecast_col:

    st.subheader("📈 12-Week SKU Forecast")

    st.write(
        "Forecasted demand vs actual demand"
    )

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

    st.subheader(
        "🗺️ Store-Level Forecast Heatmap"
    )

    st.write(
        "Forecasted demand across stores"
    )

    st.markdown(
        """
        <div style="
        height:300px;
        text-align:center;
        ">

        <div style="font-size:50px;">🗺️</div>

        <p>
        Store Demand Distribution
        </p>

        <p>
        🟢 High Demand
        </p>

        <p>
        🟡 Medium Demand
        </p>

        <p>
        🔴 Low Demand
        </p>

        <hr>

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

    st.subheader(
        "📦 Top SKUs — Forecast vs Actual"
    )

    st.markdown(
        """
        <table>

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
            <td>+3.2%</td>
        </tr>

        <tr>
            <td>PHONE-102</td>
            <td>Electronics</td>
            <td>780</td>
            <td>820</td>
            <td>-4.9%</td>
        </tr>

        <tr>
            <td>HEAD-203</td>
            <td>Accessories</td>
            <td>610</td>
            <td>590</td>
            <td>+3.4%</td>
        </tr>

        <tr>
            <td>TV-304</td>
            <td>Electronics</td>
            <td>450</td>
            <td>470</td>
            <td>-4.3%</td>
        </tr>

        <tr>
            <td>WATCH-405</td>
            <td>Wearables</td>
            <td>320</td>
            <td>310</td>
            <td>+3.2%</td>
        </tr>

        </table>
        """,
        unsafe_allow_html=True
    )


with recommendation_col:

    st.subheader(
        "🤖 AI-Powered Agent Suggestions"
    )

    st.info(
        "⚠️ Increase Laptop Inventory\n\n"
        "Forecast indicates higher demand next week.\n\n"
        "+120 Units"
    )

    st.warning(
        "📦 Reorder Accessories\n\n"
        "Current inventory is below expected demand.\n\n"
        "+80 Units"
    )

    st.info(
        "💰 Optimize Pricing\n\n"
        "Demand elasticity suggests a pricing opportunity."
    )


# ==========================================
# SENTIMENT ANALYSIS
# ==========================================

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

G.add_node(
    "Customer_101",
    type="Customer"
)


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
        # BUILD CONTEXT
        # ==========================================

        context = (
            "Relevant customer reviews:\n\n"
        )

        for review in retrieved_reviews:

            context += (
                review + "\n\n"
            )


        # ==========================================
        # KNOWLEDGE GRAPH
        # ==========================================

        context += (
            "Knowledge Graph relationships:\n"
        )

        for source, target, data in G.edges(
            data=True
        ):

            context += (
                f"{source} -> "
                f"{data['relation']} -> "
                f"{target}\n"
            )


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
2. Do NOT assume the question is about laptops.
3. Consider all products present in the retrieved context.
4. Use the customer reviews and knowledge graph.
5. Do not invent information.
6. If the requested information is not available,
   clearly say that the data is not available.
7. Give a practical business recommendation.

Provide:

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