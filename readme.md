# 🤖 Advanced RAG Chatbot

A production-style Conversational RAG (Retrieval-Augmented Generation) chatbot built using:

* Streamlit
* LangChain
* OpenAI
* ChromaDB
* Conversational Memory
* Dynamic Retrieval

This chatbot allows you to chat with your own documents using AI.

---

# 🚀 Features

## ✅ RAG Pipeline

* Document Loading
* Text Chunking
* OpenAI Embeddings
* Chroma Vector Database
* Conversational Retrieval
* Context-Aware Question Reformulation

---

## ✅ Streamlit UI

* ChatGPT-like interface
* Chat history
* Clear chat button
* Sidebar settings

---

## ✅ Dynamic AI Controls

* Select OpenAI model
* Change temperature
* Tune retrieval count (`k`)
* Toggle source visibility

---

## ✅ Advanced Metrics

Displays:

* Prompt tokens
* Completion tokens
* Total tokens
* Estimated cost
* Response time

---

# 📂 Project Structure

```text
project/
│
├── docs/
│   ├── file1.md
│   ├── file2.md
│   └── ...
│
├── chroma_db/
│
├── rag_engine.py
├── streamlit_app.py
├── requirements.txt
├── .env
└── README.md
```

---

# ⚙️ Installation

## 1. Clone Repository

```bash
git clone <your-repo-url>
cd <project-folder>
```

---

## 2. Create Virtual Environment

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Linux / Mac

```bash
python3 -m venv .venv
source .venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🔑 Environment Variables

Create a `.env` file:

```env
OPENAI_API_KEY=your_openai_api_key
```

---

# 📦 Requirements

Example `requirements.txt`:

```text
streamlit
langchain
langchain-community
langchain-openai
langchain-chroma
langchain-text-splitters
langchain-core
langchain-classic
chromadb
openai
python-dotenv
tiktoken
```

---

# 📄 Add Your Documents

Place your markdown documents inside:

```text
docs/
```

Example:

```text
docs/
├── employee_handbook.md
├── policies.md
├── architecture.md
```

---

# ▶️ Run Application

```bash
streamlit run streamlit_app.py
```

Application opens at:

```text
http://localhost:8501
```

---

# 🧠 How It Works

## Step 1 — Document Loading

Documents are loaded using:

* `DirectoryLoader`
* `TextLoader`

---

## Step 2 — Chunking

Documents are split into smaller chunks using:

* `RecursiveCharacterTextSplitter`

---

## Step 3 — Embeddings

Each chunk is converted into vector embeddings using:

* `text-embedding-3-small`

---

## Step 4 — Vector Database

Embeddings are stored inside:

* ChromaDB

Persistent storage:

```text
chroma_db/
```

---

## Step 5 — Retrieval

When user asks a question:

1. Question is embedded
2. Similar chunks are retrieved
3. Retrieved context sent to LLM
4. AI generates contextual response

---

# ⚡ Supported Models

Example supported models:

* `gpt-4o-mini`
* `gpt-4.1-mini`
* `gpt-4.1`

---

# 🎛️ Streamlit Sidebar Controls

| Setting      | Description                |
| ------------ | -------------------------- |
| Model        | Select LLM                 |
| Temperature  | Control creativity         |
| Retriever K  | Number of retrieved chunks |
| Show Sources | Toggle retrieved docs      |
| Clear Chat   | Reset conversation         |

---

# 📊 Metrics Displayed

After every response:

* Prompt Tokens
* Completion Tokens
* Total Tokens
* Estimated Cost
* Response Time

---

# 📚 Sources Display

Retrieved chunks can be displayed for transparency and debugging.

Example:

```text
Source: docs/policies.md
Preview: Employees are eligible for...
```

---

# 🛠️ Recommended Temperature

| Temperature | Behavior      |
| ----------- | ------------- |
| 0.0         | Most factual  |
| 0.3         | Balanced      |
| 0.7         | Creative      |
| 1.0         | Highly random |

Recommended for RAG:

```text
0.0 → 0.3
```

---

# 🧩 Future Improvements

Possible next upgrades:

## 📄 Multi-format Support

* PDF
* DOCX
* TXT
* HTML

---

## 📤 File Uploads

Upload documents directly from UI.

---

## ⚡ Streaming Responses

Real-time token streaming like ChatGPT.

---

## 🧠 Memory Optimization

* Chat summarization
* Sliding conversation window

---

## 🔍 Hybrid Search

* Vector + keyword search

---

## 🎯 Reranking

Improve retrieval quality using rerankers.

---

## 🔐 Authentication

* User login
* Multi-user sessions

---

## ☁️ Deployment

Deploy using:

* Streamlit Cloud
* Docker
* AWS
* Azure
* GCP

---

# 🧪 Example Questions

```text
What are employee leave policies?

Explain deployment architecture.

How many sick leaves are allowed?

What is reimbursement policy?
```

---

# 🐞 Troubleshooting

## OpenAI API Key Error

Ensure `.env` contains:

```env
OPENAI_API_KEY=your_key
```

---

## Empty Responses

Check:

* documents exist in `docs/`
* embeddings created successfully
* Chroma DB generated

---

## Slow Responses

Possible reasons:

* large chat history
* large retrieved chunks
* high retriever K
* bigger models

---

# 📌 Notes

* Vector DB persists locally
* Documents are embedded only once
* Retrieval happens dynamically per question
* Chat history improves conversational understanding

---

# ❤️ Built With

* Streamlit
* LangChain
* OpenAI
* ChromaDB

---

# 📜 License

MIT License

```
```
