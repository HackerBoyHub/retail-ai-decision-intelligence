# retail-ai-decision-intelligence
A GraphRAG-based retail intelligence platform combining customer sentiment analysis, semantic review retrieval, Knowledge Graphs, sales forecasting, and local LLM-powered business recommendations
https://drive.google.com/drive/folders/1Ena7VJKudntBdeYzDnT1UAHjnai_qD4u?usp=sharing this is where CSV file
# Large Language Model Augmented Retail Decision Intelligence Platform

A GraphRAG-style retail intelligence platform that combines customer sentiment analysis, semantic review retrieval, Knowledge Graphs, sales forecasting, and a local Large Language Model to generate business insights and recommendations.

---

## Project Overview

Retail businesses generate large amounts of data from customer reviews, sales transactions, and purchase histories. However, these data sources are often analyzed separately.

This project integrates multiple AI techniques into a single retail decision intelligence platform.

The system combines:

- Customer sentiment analysis
- Semantic search using a vector database
- Knowledge Graph relationships
- Retail sales forecasting
- Large Language Model (LLM) reasoning
- Interactive Streamlit dashboard

The goal is to transform raw retail data into actionable business insights and recommendations.

---

## Architecture

```text
                    RETAIL DATA
                        |
        +---------------+---------------+
        |               |               |
        ↓               ↓               ↓
 Amazon Reviews     M5 Sales       Retail Orders
        |               |               |
        ↓               ↓               ↓
   DistilBERT        Prophet        NetworkX
        |               |               |
        ↓               ↓               ↓
 Sentiment          Forecasting    Knowledge Graph
        |               |               |
        ↓               |               |
     ChromaDB          |               |
 Semantic Retrieval    |               |
        |               |               |
        +---------------+---------------+
                        ↓
                Combined Context
                        |
                        ↓
                 Llama 3.2 3B
                        |
                     Ollama
                        |
                        ↓
             Business Explanation
                        |
                        ↓
              Recommendation
                        |
                        ↓
                  Streamlit
                   Dashboard
