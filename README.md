<div align="center">

# 🤖 NVIDIA RAG CHATBOT

### Intelligent Document Question Answering Using Retrieval-Augmented Generation

An AI-powered document assistant that transforms static PDF documents into interactive knowledge sources using NVIDIA Nemotron, LangChain, FastEmbed and Qdrant.

<br/>

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NVIDIA](https://img.shields.io/badge/NVIDIA-Nemotron-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-Framework-1C3C3C?style=for-the-badge)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20Database-DC244C?style=for-the-badge)
![License](https://img.shields.io/badge/License-Educational-blue?style=for-the-badge)

<br/>

**Developed by Rishikesh Gupta**

[GitHub](https://github.com/rg8811433-design) • [Report Bug](https://github.com/rg8811433-design/NVIDIA-RAG-CHATBOT/issues)

</div>

---

## 📌 Overview

NVIDIA RAG Chatbot is an AI-powered document question-answering system built using **Retrieval-Augmented Generation (RAG)**.

The application enables users to interact with PDF documents through natural language queries. Instead of relying exclusively on the pretrained knowledge of an LLM, the system retrieves relevant information from the uploaded document and provides context-aware responses.

The project integrates NVIDIA Nemotron for response generation, FastEmbed for vector embeddings, Qdrant for vector storage and LangChain for orchestration.

The initial implementation uses an Operating Systems textbook as its knowledge source.

## ✨ Key Features

- **PDF Processing:** Extracts textual information from PDF documents using PyMuPDF.
- **Intelligent Text Chunking:** Splits large documents into smaller, manageable text segments.
- **Semantic Embeddings:** Converts document chunks into numerical vector representations using FastEmbed.
- **Vector Database:** Stores and retrieves document embeddings using Qdrant.
- **AI-Powered Responses:** Uses NVIDIA Nemotron to generate contextual answers.
- **Context-Aware Retrieval:** Retrieves relevant document sections based on user questions.
- **Conversational Memory:** Supports follow-up questions using conversation history.
- **Source References:** Displays the PDF page numbers associated with retrieved information.
- **Persistent Storage:** Saves the vector index locally to avoid repeated document indexing.

## 🏗️ System Architecture

```text
                 USER
                   |
                   v
            Natural Language
                Question
                   |
                   v
          QUESTION PROCESSING
                   |
                   v
          QUERY EMBEDDINGS
                   |
                   v
          QDRANT VECTOR SEARCH
                   |
                   v
          RELEVANT DOCUMENTS
                   |
                   v
           CONTEXT GENERATION
                   |
                   v
          NVIDIA NEMOTRON LLM
                   |
                   v
           GENERATED ANSWER
                   |
                   v
        ANSWER + SOURCE PAGES
```

### Document Indexing Pipeline

```text
             PDF DOCUMENT
                   |
                   v
             PyMuPDF Loader
                   |
                   v
            TEXT EXTRACTION
                   |
                   v
          RECURSIVE TEXT SPLITTER
                   |
                   v
             FASTEMBED
                   |
                   v
          VECTOR EMBEDDINGS
                   |
                   v
           QDRANT DATABASE
```

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| LangChain | RAG pipeline orchestration |
| NVIDIA Nemotron | Large Language Model |
| FastEmbed | Text embedding generation |
| Qdrant | Vector database and similarity search |
| PyMuPDF | PDF document processing |
| LangChain Text Splitters | Document chunking |
| Python-dotenv | Environment variable management |

## 📂 Project Structure

```text
NVIDIA-RAG-CHATBOT/
│
├── data/
│   └── documents/
│       └── OperatingSystems.pdf
│
├── src/
│   └── document_loader.py
│
├── qdrant_db/
│
├── main.py
├── test_pdf.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

**Note:** The PDF document, `.env` file and local Qdrant database are excluded from the GitHub repository.

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/rg8811433-design/NVIDIA-RAG-CHATBOT.git
```

### 2. Navigate to the Project Directory

```bash
cd NVIDIA-RAG-CHATBOT
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure NVIDIA API Credentials

Create a `.env` file in the root directory.

Add your NVIDIA API key:

```env
NVIDIA_API_KEY=your_nvidia_api_key
```

Obtain your API credentials from the [NVIDIA Developer Platform](https://build.nvidia.com/).

**Security:** Never commit your `.env` file or expose your API credentials publicly.

### 6. Add Your PDF Document

Place your PDF document inside:

```text
data/documents/
```

The application automatically detects a PDF in this directory.

### 7. Run the Application

```bash
python main.py
```

On the first execution, the application loads the PDF, extracts text, generates embeddings and indexes the document in Qdrant.

Subsequent executions reuse the existing vector index.

## 💬 Example Queries

Once the chatbot starts, users can ask questions such as:

```text
What is an Operating System?

Explain process management.

What are the different CPU scheduling algorithms?

Explain memory management.

What is a deadlock?

Explain virtual memory.
```

The chatbot retrieves relevant document sections and generates answers using NVIDIA Nemotron.

It also displays the PDF page references associated with the retrieved content.

### Available Commands

| Command | Description |
|---|---|
| `exit` | Close the chatbot |
| `clear` | Clear conversation history |

## 🔍 How RAG Works

Retrieval-Augmented Generation combines information retrieval with generative AI.

This project follows three primary stages:

**1. Retrieval**

The user's question is converted into an embedding and compared against document vectors stored in Qdrant.

**2. Augmentation**

The most relevant document chunks are retrieved and added to the LLM's context.

**3. Generation**

NVIDIA Nemotron uses the retrieved context to generate a relevant response.

This approach helps ground answers in the supplied document rather than relying entirely on the model's general knowledge.

## 🚀 Future Enhancements

- Interactive Streamlit chatbot interface.
- Multiple PDF document support.
- Drag-and-drop document uploads.
- Improved retrieval and ranking strategies.
- Chat history persistence.
- AWS cloud deployment.
- Document management dashboard.
- Enhanced source citations and document previews.

## 🎯 Learning Outcomes

Through this project, the following concepts are explored:

- Retrieval-Augmented Generation architecture.
- Large Language Model integration.
- Vector embeddings and semantic search.
- Vector database management.
- PDF processing and text extraction.
- Prompt engineering.
- Conversational AI.
- Python application development.

## 👨‍💻 Developer

**Rishikesh Gupta**

B.Tech – Computer Science and Engineering  
Specialization: Data Science & Artificial Intelligence

GitHub: [@rg8811433-design](https://github.com/rg8811433-design)

---

## 📜 Disclaimer

This project is developed for educational and research purposes.

NVIDIA, LangChain, Qdrant and other referenced technologies belong to their respective owners.

The project does not redistribute third-party copyrighted textbook content.

---

<div align="center">

### ⭐ If you find this project interesting, consider giving it a star!

**Built with Python, NVIDIA Nemotron and RAG Technology.**

</div>
