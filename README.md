# 01 - AI-Powered Quiz Generator

An intelligent candidate assessment and study quiz generator that analyzes uploaded documents (PDF, DOCX, TXT, MD) using **Ollama Local LLM**, **LangChain**, and **Vector DB chunking** to automatically formulate multiple-choice questions (MCQs) with answer options, correct keys, and conceptual rationale.

---

## Features
- **Multi-Format Document Ingestion**: Supports `.pdf`, `.docx`, `.doc`, `.txt`, and `.md`.
- **Vector Chunking & Retrieval**: Splits documents with `RecursiveCharacterTextSplitter` and performs semantic retrieval for targeted topic generation.
- **Customizable Assessment Settings**:
  - Select question count (3, 5, 10, 15).
  - Select difficulty level (Easy, Medium, Hard).
  - Specify focus keywords/topics.
- **Interactive Browser Testing**: Real-time quiz taking with immediate scoring, correct/wrong indicator breakdown, and conceptual explanations.
- **JSON Export**: Export assessment suites for LMS or offline usage.

---

## Setup & Running

1. **Prerequisites**: Ensure Ollama is running (`ollama serve` or desktop app) and you have a model pulled:
   ```bash
   ollama pull qwen2.5-coder:7b
   ```
2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the Application**:
   ```bash
   python app.py
   ```
4. Open your browser and navigate to: **`http://localhost:5001`**
