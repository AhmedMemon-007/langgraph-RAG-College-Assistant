# 🎓 LangGraph RAG College Assistant

A chatbot that answers student questions about **academics** and **fees** using the college's official PDF documents. It is built with **LangGraph**, **LangChain**, **Chroma** and **Qwen2.5-72B-Instruct** (through the Hugging Face Inference API).

It also includes an optional **LLM-as-a-judge** check (faithfulness check). A second LLM call compares the bot's answer with the retrieved document chunks and tells you which parts of the answer are **not** written in the documents.

![How the College Assistant works](architecture.png)

---
URL= https://rag-college-assistant-ahmed007.streamlit.app/
---
## Features

- **Question routing:** an LLM classifies each question as `academic`, `fee` or `general`.
- **Separate retrieval for each document:** academic questions search the academic handbook, and fee questions search the fee structure.
- **Programme-aware answers:** the student picks **BCA**, **BBA** or **B.Com (H)**, and the answer focuses on that programme.
- **Grounded answers:** the answer prompt tells the model to use **only** the retrieved context, and to say so when information is missing.
- **Chat history:** earlier messages are used to understand follow-up questions.
- **AI judge (optional):** checks whether every fact in the answer is in the retrieved context.
- **Two interfaces:** a Streamlit web app (`app.py`) and a terminal chat (`RAG.py`).

---

## How it works

### 1. Build the database (`create_database.py`)
1. `PyPDFLoader` loads the PDF, one document per page.
2. `RecursiveCharacterTextSplitter` splits the text into chunks (`chunk_size=1000`, `chunk_overlap=200`).
3. Each chunk is turned into a vector with the `sentence-transformers/all-MiniLM-L6-v2` embedding model.
4. The vectors are saved in a **Chroma** database in the folder `<pdf name>_retriever/`.
   If this folder already exists, it is loaded instead of rebuilt.
5. Retrieval uses **MMR** (`k=2`, `fetch_k=10`, `lambda_mult=0.5`) inside a **MultiQueryRetriever**. The MultiQueryRetriever uses the LLM to write several versions of the question, which helps it find better chunks.

### 2. Answer a question (`RAG.py`, LangGraph)

```
START → classifier → academic ┐
                   → fee      ├→ response → END
                   → general ┘
```

| Node | What it does |
|---|---|
| `classifier` | Labels the question `academic`, `fee` or `general` |
| `academic` | Retrieves chunks from `academics_handbook.pdf` |
| `fee` | Retrieves chunks from `fee_structure.pdf` |
| `general` | No retrieval (sets context to `NO_RETRIEVAL_NEEDED`) |
| `response` | Writes the final answer from the chunks, the programme and the chat history |

### 3. Check the answer (`judge.py`, optional)
If the judge is on **and** the question used retrieved chunks, `judgeLLM()` sends the context and the answer to the LLM:
- If every fact is in the context, it returns `ALL SUPPORTED`.
- Otherwise, it returns one line per missing fact:
  `Not supported because "<fact>" is not written in the context.`

General questions (greetings, small talk) are not judged, because they have no context.

---

## Project structure

```
College Assistant/
├── app.py                  # Streamlit web app
├── RAG.py                  # LangGraph workflow + terminal chat
├── judge.py                # LLM-as-a-judge (faithfulness check)
├── create_database.py      # PDF loading, chunking, embeddings, Chroma, retriever
├── academics_handbook.pdf  # Source document: academic rules and BCA course structure
├── fee_structure.pdf       # Source document: fees, payments, refunds, scholarships
├── architecture.png        # Flow diagram used in this README
├── requirements.txt
└── .gitignore              # Ignores .env, myenv/, __pycache__/, *_retriever/
```

---

## Setup

**1. Clone the repository**
```bash
git clone https://github.com/AhmedMemon-007/langgraph-RAG-College-Assistant.git
cd langgraph-RAG-College-Assistant
```

**2. Create and activate a virtual environment**
```bash
python -m venv myenv
# Windows
myenv\Scripts\activate
# macOS / Linux
source myenv/bin/activate
```

**3. Install the packages**
```bash
pip install -r requirements.txt
```

**4. Add your Hugging Face token**

Create a file named `.env` in the project folder:
```
HF_TOKEN=your_hugging_face_token_here
```
You can create a token at <https://huggingface.co/settings/tokens>. The `.env` file is in `.gitignore`, so it will not be uploaded.

---

## Usage

### Web app (Streamlit)
```bash
streamlit run app.py
```
- Choose your programme in the sidebar.
- Turn on **"Check answers with AI"** to judge each answer.
- Ask a question in the chat box.

### Terminal
```bash
python RAG.py
```
Choose your programme (1, 2 or 3), then type your question. After each question, the bot asks whether the answer should be judged by AI (`yes` / `no`). Type `exit` or `quit` to leave.

The first run builds the Chroma databases (`*_retriever/` folders). Later runs load them, so they start faster.

---

## Example questions

| Question | Route |
|---|---|
| What is the first year fee for BBA? | fee |
| What is the late fee if I pay 20 days late? | fee |
| Which scholarships are available? | fee |
| What is the minimum attendance required? | academic |
| How are marks divided in theory papers? | academic |
| What subjects are in BCA Semester I? | academic |
| Hi, how are you? | general |

---

## Example judge output

**Supported answer**
> ✅ All facts are supported by the documents.

**Answer with a fact that is not in the retrieved chunks**
> Not supported because "Total Rs. 1,12,500" is not written in the context.

---

## Known limitations

- **Page boundaries:** `PyPDFLoader` creates one document per page, so a chunk never crosses a page. A table that continues onto the next page (for example, the BBA fee table in `fee_structure.pdf`) can be split, and the second half may not be retrieved.
- **Only 2 chunks per query:** with `k=2`, some answers may miss information.
- **The judge is also an LLM:** it can sometimes be too strict or too lenient, and the same model is used for answering and judging.
- **Rebuilding the database:** if you change the chunking settings, delete the `*_retriever/` folders so the databases are rebuilt.
- The documents only contain **yearly** fees, not semester fees.

---

## Tech stack

- **LangGraph**: workflow graph and routing
- **LangChain** (`langchain-huggingface`, `langchain-community`, `langchain-text-splitters`, `langchain-chroma`, `langchain-classic`)
- **Qwen/Qwen2.5-72B-Instruct**: LLM via the Hugging Face Inference API
- **sentence-transformers/all-MiniLM-L6-v2**: embeddings
- **Chroma**: vector database
- **Streamlit**: web interface
- **pypdf**: PDF loading
