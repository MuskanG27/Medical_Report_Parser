import streamlit as st
import pdfplumber
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import os

# --- PAGE CONFIG ---
st.set_page_config(page_title="AI Blood Report Researcher", layout="wide")


# --- RESEARCH LOGIC (Classes) ---

@st.cache_resource
def load_embedding_model():
    """Caches the model so it doesn't reload on every click."""
    return SentenceTransformer('all-MiniLM-L6-v2')


class MedicalAIParser:
    def __init__(self):
        # Clinical Knowledge Base for Anomaly Detection
        self.knowledge_base = {
            "haemoglobin": {"min": 13.5, "max": 17.5, "label": "Low Hemoglobin (Anemia)"},
            "total cholesterol": {"min": 0, "max": 200, "label": "High Cholesterol"},
            "tsh": {"min": 0.4, "max": 4.0, "label": "Thyroid Imbalance"}
        }

    def extract_and_analyze(self, uploaded_file):
        detected_issues = []
        # Robust strategy to handle tables with or without visible grid lines
        settings = {"vertical_strategy": "text", "horizontal_strategy": "text"}

        with pdfplumber.open(uploaded_file) as pdf:
            page = pdf.pages[0]
            table = page.extract_table(settings)

            if table is None:
                st.error("❌ No tabular data found. Ensure the PDF has a clear report format.")
                return []

            for row in table:
                if not row or len(row) < 2: continue
                test_name = str(row[0]).lower().strip()

                if test_name in self.knowledge_base:
                    try:
                        val = float(str(row[1]).replace(',', '').strip())
                        ref = self.knowledge_base[test_name]

                        status = None
                        if val < ref['min']:
                            status = "Low"
                        elif val > ref['max']:
                            status = "High"

                        if status:
                            detected_issues.append({
                                "test": test_name.title(),
                                "value": val,
                                "status": status,
                                "condition": ref['label']
                            })
                    except (ValueError, TypeError):
                        continue
        return detected_issues


class HealthRAG:
    def __init__(self, blogs):
        self.blogs = blogs
        self.model = load_embedding_model()

        # Build Vector Index (FAISS)
        contents = [b['content'] for b in blogs]
        self.embeddings = self.model.encode(contents)
        self.index = faiss.IndexFlatL2(self.embeddings.shape[1])
        self.index.add(np.array(self.embeddings))

    def get_advice(self, issues):
        final_results = []
        for issue in issues:
            query = f"Lifestyle advice for {issue['condition']}"
            query_vec = self.model.encode([query])

            # Semantic search using Cosine Similarity via L2 distance
            D, I = self.index.search(np.array(query_vec), k=1)
            best_match = self.blogs[I[0][0]]

            final_results.append({
                "Parameter": issue['test'],
                "Measured Value": issue['value'],
                "Finding": f"{issue['status']} ({issue['condition']})",
                "Actionable Advice": best_match['content'],
                "Reference Article": best_match['title'],
                "AI_Confidence": round(float(1 / (1 + D[0][0])), 2)
            })
        return final_results


# --- UI IMPLEMENTATION ---

st.title("🔬 AI Clinical Research Pipeline")
st.markdown("""
This tool uses **Layout-Aware PDF Extraction** and **Semantic Vector Search (RAG)** to provide research-grade medical insights.
""")

# 1. Sidebar: Knowledge Base Management
st.sidebar.header("Health Blog Repository")
sample_blogs = [
    {"title": "Iron Deficiency Guide",
     "content": "To improve low hemoglobin, eat iron-rich foods like spinach and lean meats. Pair with Vitamin C."},
    {"title": "Heart Health Tips",
     "content": "Manage high cholesterol by reducing saturated fats and increasing daily fiber intake like oats."},
    {"title": "Thyroid Management",
     "content": "Thyroid levels fluctuate based on iodine intake. Consult a specialist for hormonal balance."}
]
st.sidebar.write(pd.DataFrame(sample_blogs))

# 2. Main Area: File Upload
uploaded_file = st.file_uploader("Upload Blood Report (PDF)", type=["pdf"])

if uploaded_file is not None:
    with st.spinner("Analyzing report structure and metrics..."):
        # Process the report
        parser = MedicalAIParser()
        anomalies = parser.extract_and_analyze(uploaded_file)

        if anomalies:
            st.success(f"✅ Found {len(anomalies)} health anomalies.")

            # Run the RAG engine
            rag_engine = HealthRAG(sample_blogs)
            output_data = rag_engine.get_advice(anomalies)

            # Display Results
            st.subheader("Research Summary & Recommendations")
            st.dataframe(pd.DataFrame(output_data), use_container_width=True)

            # Advanced JSON Output (for CRM integration demo)
            with st.expander("View Structured JSON for CRM Integration"):
                st.json(output_data)
        else:
            st.info("No anomalies detected based on current reference ranges.")

st.divider()
st.info(
    "💡 **Research Note:** This pipeline uses FAISS for sub-millisecond similarity search, making it ready for million-scale document repositories.")