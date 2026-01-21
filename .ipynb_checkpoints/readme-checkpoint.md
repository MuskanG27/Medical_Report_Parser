# AI-Powered Blood Test Analysis Pipeline
### *Research Scientist Candidate Assignment*

## 1. Project Objective
This project implements a robust, end-to-end AI pipeline designed to transform unstructured medical PDF reports into actionable, semantically-enriched health insights. The system prioritizes **Explainability**, **Layout-Aware Extraction**, and **Retrieval-Augmented Generation (RAG)** to meet the standards of a production-grade research environment.

## 2. Technical Architecture & Research Innovations

### A. Layout-Aware PDF Parsing
* **Challenge**: Standard PDF parsers often scramble tabular data, causing a loss of context between test names and results.
* **Research Solution**: Implemented `pdfplumber` with a "text-based" vertical and horizontal strategy. This allows the system to identify columns based on text alignment even in PDFs without explicit grid lines, ensuring high data integrity.

### B. Semantic Retrieval Engine (RAG)
* **Challenge**: Traditional keyword matching (TF-IDF) fails when terminology varies (e.g., "Anemia" vs. "Low Haemoglobin").
* **Research Solution**: Integrated a **Sentence Transformer (`all-MiniLM-L6-v2`)** to map medical issues and blog content into a common vector space.
* **Vector Database**: Utilized **FAISS (Facebook AI Similarity Search)** for high-efficiency, sub-millisecond retrieval.

### C. Explainability (Match Confidence)
* **Feature**: Every suggestion includes an **AI Confidence Score** based on the Euclidean distance in the vector space.
* **Purpose**: In clinical research, providing transparency regarding the AI's retrieval certainty is critical for responsible model deployment.

## 3. Setup and Execution

### Prerequisites
* Python 3.9+
* Dependencies: `pip install streamlit pdfplumber sentence-transformers faiss-cpu reportlab pandas`

### Running the App
1.  Navigate to the project directory in your terminal.
2.  Run the application:
    ```bash
    streamlit run app.py
    ```

## 4. Limitations & Future Research
* **OCR Integration**: Future iterations would include an OCR layer (e.g., Tesseract) to handle scanned/non-digital PDFs.
* **Demographic Normalization**: Expanding the Knowledge Base to adjust reference ranges based on patient age and gender.
* **LLM Summarization**: Utilizing an LLM to synthesize multiple retrieved blog sources into a single, cohesive patient summary.