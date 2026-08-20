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

<img width="1392" height="757" alt="image" src="https://github.com/user-attachments/assets/ec8a493b-c4b1-4b67-937f-5052a9311d8c" />

<img width="1420" height="825" alt="image" src="https://github.com/user-attachments/assets/9eac3d07-140e-4a88-9556-d1dbdb6a4f1f" />



as you can see clearly based on it analyse clearlyy
<img width="1407" height="588" alt="image" src="https://github.com/user-attachments/assets/4f4ee1fe-e81a-43ad-a3fb-d9da4aa64b64" />


<img width="1451" height="363" alt="image" src="https://github.com/user-attachments/assets/40a4eb2c-58f0-46e8-9237-d0f833178daf" />


<img width="1406" height="751" alt="image" src="https://github.com/user-attachments/assets/ab7194dc-3284-4b87-81a1-1a32e0768509" />





                  Streamlit
                   Dashboard
