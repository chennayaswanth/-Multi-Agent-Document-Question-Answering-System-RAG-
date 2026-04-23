# 🤖 Multi-Agent Document Question Answering System (RAG)

[![HuggingFace Space](https://img.shields.io/badge/🤗%20Live%20Demo-HuggingFace-blue)](https://huggingface.co/spaces/yash2907/multi-agent-document-ai)
[![Python](https://img.shields.io/badge/Python-3.11-green)](https://python.org)

A **Multi-Agent AI system** for document-grounded question answering using Retrieval-Augmented Generation (RAG). Upload any PDF and get accurate, refined answers powered by a **Writer-Critic agent architecture**.

---

## ✨ How It Works

```
User Question + PDF Upload
         ↓
  ┌─────────────────────┐
  │   Research Agent    │  ← FAISS semantic search (top-3 chunks)
  └─────────────────────┘
         ↓
  ┌─────────────────────┐
  │    Writer Agent     │  ← flan-t5-base generates structured answer
  └─────────────────────┘
         ↓
  ┌─────────────────────┐
  │    Critic Agent     │  ← flan-t5-small reviews: ACCEPT or REVISE
  └─────────────────────┘
         ↓
     Final Answer
```

---

## 🤖 Agent Roles

| Agent | Model | Role |
|-------|-------|------|
| Research Agent | FAISS + MiniLM embeddings | Retrieves relevant PDF chunks |
| Writer Agent | `google/flan-t5-base` | Generates structured answer |
| Critic Agent | `google/flan-t5-small` | Reviews quality, gives feedback |

---

## 🚀 Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/chennayaswanth/multi-agent-document-qa-rag
cd multi-agent-document-qa-rag

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the Gradio app
python app.py
```

Open your browser at `http://localhost:7860`

---

## 📁 Project Structure

```
multi-agent-document-qa-rag/
│
├── app.py               ← Gradio app (full multi-agent pipeline)
├── pipeline.py          ← Standalone pipeline script (Colab dev)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🔑 Key Engineering Details

- **No external API needed** — runs entirely on open-source HuggingFace models
- **FAISS** vector store with `sentence-transformers/all-MiniLM-L6-v2` embeddings
- **Writer-Critic loop** — Critic reviews Writer output before returning to user
- **LangChain** used for prompt templating and agent orchestration
- Supports any PDF — research papers, job descriptions, lecture notes, contracts

---

## 🛠️ Tech Stack

`Python` · `PyTorch` · `Hugging Face Transformers` · `LangChain` · `FAISS` · `Gradio` · `Google Colab`

---

## 👤 Author

**Yaswanth Chenna**
[![LinkedIn](https://img.shields.io/badge/LinkedIn-chennayaswanth-blue)](https://linkedin.com/in/chennayaswanth)
[![GitHub](https://img.shields.io/badge/GitHub-chennayaswanth-black)](https://github.com/chennayaswanth)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-yash2907-yellow)](https://huggingface.co/yash2907)
