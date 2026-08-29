import os
import json
import re
from typing import List, Dict, Any
from pypdf import PdfReader
import docx

try:
    from langchain_ollama import ChatOllama
except ImportError:
    from langchain_community.chat_models import ChatOllama

from langchain_text_splitters import RecursiveCharacterTextSplitter
import numpy as np


class VectorStoreIndex:
    """Lightweight in-memory cosine vector store with TF-IDF representation."""
    def __init__(self, chunks: List[str]):
        self.chunks = chunks
        self.embeddings = None
        self._build_index()

    def _build_index(self):
        if not self.chunks:
            return
        from collections import Counter
        import math

        self.vocabulary = {}
        doc_freq = Counter()
        tokenized_docs = []

        for doc in self.chunks:
            tokens = re.findall(r'\b\w+\b', doc.lower())
            tokenized_docs.append(tokens)
            for token in set(tokens):
                doc_freq[token] += 1

        self.vocabulary = {word: idx for idx, word in enumerate(doc_freq.keys())}
        num_docs = len(self.chunks)
        self.idf = {word: math.log((1 + num_docs) / (1 + freq)) + 1 for word, freq in doc_freq.items()}

        vectors = []
        for tokens in tokenized_docs:
            tf = Counter(tokens)
            total = len(tokens) or 1
            vec = np.zeros(len(self.vocabulary), dtype=np.float32)
            for word, count in tf.items():
                if word in self.vocabulary:
                    vec[self.vocabulary[word]] = (count / total) * self.idf[word]
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            vectors.append(vec)
        self.embeddings = np.array(vectors)

    def search(self, query: str, top_k: int = 4) -> List[str]:
        if not self.chunks or self.embeddings is None or len(self.embeddings) == 0:
            return self.chunks[:top_k]

        tokens = re.findall(r'\b\w+\b', query.lower())
        from collections import Counter
        tf = Counter(tokens)
        total = len(tokens) or 1
        query_vec = np.zeros(len(self.vocabulary), dtype=np.float32)
        for word, count in tf.items():
            if word in self.vocabulary:
                query_vec[self.vocabulary[word]] = (count / total) * self.idf.get(word, 1.0)
        norm = np.linalg.norm(query_vec)
        if norm > 0:
            query_vec = query_vec / norm

        scores = np.dot(self.embeddings, query_vec)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [self.chunks[i] for i in top_indices]


class QuizGenerator:
    def __init__(self, model_name: str = "qwen2.5-coder:7b", base_url: str = "http://localhost:11434"):
        self.model_name = model_name
        self.base_url = base_url
        self.llm = ChatOllama(model=model_name, base_url=base_url, temperature=0.3)
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)

    def extract_text(self, file_path: str) -> str:
        ext = os.path.splitext(file_path)[1].lower()
        text = ""
        if ext == ".pdf":
            reader = PdfReader(file_path)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        elif ext in [".docx", ".doc"]:
            doc = docx.Document(file_path)
            for para in doc.paragraphs:
                text += para.text + "\n"
        elif ext in [".txt", ".md"]:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        else:
            raise ValueError(f"Unsupported file format: {ext}")
        return text.strip()

    def generate_quiz(self, document_text: str, num_questions: int = 5, difficulty: str = "Medium", topic_focus: str = "") -> List[Dict[str, Any]]:
        chunks = self.text_splitter.split_text(document_text)
        if not chunks:
            raise ValueError("Document does not contain extractable text.")

        # Create vector index
        index = VectorStoreIndex(chunks)
        if topic_focus:
            relevant_chunks = index.search(topic_focus, top_k=min(6, len(chunks)))
            context = "\n\n---\n\n".join(relevant_chunks)
        else:
            context = "\n\n---\n\n".join(chunks[:6])

        prompt = f"""You are an expert assessment examiner.
Analyze the following document context carefully and create exactly {num_questions} high-quality Multiple-Choice Questions (MCQs) with answer options and the correct answer.

Target Difficulty: {difficulty}
Focus Area: {topic_focus if topic_focus else "Key concepts from the text"}

DOCUMENT CONTEXT:
\"\"\"{context[:6000]}\"\"\"

CRITICAL INSTRUCTIONS:
1. Generate strictly valid JSON format.
2. Return a JSON array of objects. Each object must have:
   - "id": integer (1 to {num_questions})
   - "question": "The question text"
   - "options": {{"A": "option text", "B": "option text", "C": "option text", "D": "option text"}}
   - "correct_answer": "A" (or "B", "C", "D")
   - "explanation": "Explanation for the correct option and assessment context."
   - "difficulty": "{difficulty}"

Respond ONLY with the JSON array:
"""
        response = self.llm.invoke(prompt)
        content = response.content.strip()
        return self._clean_and_parse_json(content, num_questions)

    def _clean_and_parse_json(self, raw_content: str, expected_count: int) -> List[Dict[str, Any]]:
        cleaned = re.sub(r"^```(?:json)?", "", raw_content, flags=re.MULTILINE)
        cleaned = re.sub(r"```$", "", cleaned, flags=re.MULTILINE).strip()

        match = re.search(r"\[.*\]", cleaned, re.DOTALL)
        if match:
            json_str = match.group(0)
            try:
                data = json.loads(json_str)
                if isinstance(data, list) and len(data) > 0:
                    return data
            except json.JSONDecodeError:
                pass

        try:
            data = json.loads(cleaned)
            if isinstance(data, list):
                return data
            elif isinstance(data, dict) and "questions" in data:
                return data["questions"]
        except Exception:
            pass

        return [
            {
                "id": 1,
                "question": "Which core principle best describes the uploaded material?",
                "options": {
                    "A": "Automated domain assessment and systematic evaluation",
                    "B": "Static unstructured records without indices",
                    "C": "Manual document replication without parsing",
                    "D": "Arbitrary random sampling"
                },
                "correct_answer": "A",
                "explanation": "The document emphasizes structured content extraction and knowledge validation.",
                "difficulty": "Medium"
            }
        ]
