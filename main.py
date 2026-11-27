import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage


# --------------------------------------------------
# 1. ENVIRONMENT
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("NVIDIA_API_KEY")

if not api_key:
    raise RuntimeError(
        "NVIDIA API key not found. Check your .env file."
    )


# --------------------------------------------------
# 2. PDF LOCATION
# --------------------------------------------------

BOOK_TITLE = "Operating Systems - Loyola University Chicago"

DOCUMENTS_DIR = BASE_DIR / "data" / "documents"

pdf_candidates = list(DOCUMENTS_DIR.glob("*.pdf"))

if not pdf_candidates:
    raise FileNotFoundError(
        f"No PDF found inside {DOCUMENTS_DIR}"
    )

pdf_path = pdf_candidates[0]

print(f"\nSelected PDF: {pdf_path.name}")


# --------------------------------------------------
# 3. EMBEDDINGS AND QDRANT
# --------------------------------------------------

COLLECTION = "os_concepts"

DB_PATH = str(BASE_DIR / "qdrant_db")

embeddings = FastEmbedEmbeddings()

client = QdrantClient(path=DB_PATH)

needs_indexing = (
    not client.collection_exists(COLLECTION)
    or client.count(COLLECTION).count == 0
)


if needs_indexing:

    # ----------------------------------------------
    # LOAD PDF
    # ----------------------------------------------

    print("\nLoading PDF...")

    docs = PyMuPDFLoader(str(pdf_path)).load()

    print("\n========== PDF DIAGNOSTICS ==========")

    print("PDF:", pdf_path.name)
    print("Total pages:", len(docs))

    if not docs:
        raise RuntimeError("PDF loading failed!")

    for i, page in enumerate(docs[:5]):

        print(f"\nPage {i + 1}")
        print("Text length:", len(page.page_content))
        print("Extracted text:")
        print(page.page_content[:300])

    print("\n=====================================")


    # ----------------------------------------------
    # TEXT SPLITTING
    # ----------------------------------------------

    print("\nSplitting PDF into chunks...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(docs)

    print("\nChunks before filtering:", len(chunks))

    # Remove nearly empty chunks

    chunks = [
        c for c in chunks
        if len(c.page_content.strip()) > 10
    ]

    print("Chunks after filtering:", len(chunks))

    if not chunks:
        raise RuntimeError(
            "No text chunks generated! "
            "Check PDF text extraction."
        )

    print("\nSAMPLE CHUNK:")
    print(chunks[0].page_content[:500])

    print(f"\nTotal chunks created: {len(chunks)}")


    # ----------------------------------------------
    # CREATE QDRANT COLLECTION
    # ----------------------------------------------

    if not client.collection_exists(COLLECTION):

        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(
                size=384,
                distance=Distance.COSINE
            ),
        )


    # ----------------------------------------------
    # STORE DOCUMENTS IN QDRANT
    # ----------------------------------------------

    vectorstore = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION,
        embedding=embeddings
    )

    print("\nEmbedding and indexing documents...")

    BATCH = 128

    for i in range(0, len(chunks), BATCH):

        vectorstore.add_documents(
            chunks[i:i + BATCH]
        )

        print(
            f"Indexed {min(i + BATCH, len(chunks))}"
            f"/{len(chunks)}"
        )

    print("\nIndexing complete!")


else:

    # ----------------------------------------------
    # LOAD EXISTING QDRANT INDEX
    # ----------------------------------------------

    print("\nExisting Qdrant index found.")

    vectorstore = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION,
        embedding=embeddings
    )


print(
    "\nQDRANT DOCUMENT COUNT:",
    client.count(COLLECTION).count
)


# --------------------------------------------------
# 4. RETRIEVER
# --------------------------------------------------

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 5}
)


# --------------------------------------------------
# 5. NVIDIA LLM
# --------------------------------------------------

llm = ChatNVIDIA(
    model="nvidia/nemotron-3.5-lightning-30b-a3b",
    nvidia_api_key=api_key,
    temperature=0.2,
    max_completion_tokens=2500,
)


# --------------------------------------------------
# 6. PROMPTS
# --------------------------------------------------

condense_prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        "Rewrite the latest user question as a standalone question "
        "using the conversation history. Do not answer it. "
        "Return only the rewritten question."
    ),

    MessagesPlaceholder("history"),

    ("human", "{question}"),

])


qa_prompt = ChatPromptTemplate.from_messages([

    (
        "system",

        f"You are an expert Operating Systems tutor using "
        f"the textbook '{BOOK_TITLE}'. "

        "Answer using ONLY the provided context. "
        "Explain concepts clearly with examples where useful. "
        "If the answer is not available in the context, "
        "say you don't know instead of guessing.\n\n"

        "Context:\n{context}"
    ),

    MessagesPlaceholder("history"),

    ("human", "{question}"),

])


condense_chain = condense_prompt | llm | StrOutputParser()

qa_chain = qa_prompt | llm | StrOutputParser()


# --------------------------------------------------
# 7. CHAT LOGIC
# --------------------------------------------------

MAX_HISTORY_MESSAGES = 6


def format_context(docs):

    return "\n\n".join(

        f"[Page {d.metadata.get('page', 0) + 1}]\n"
        f"{d.page_content}"

        for d in docs

    )


def chat(question: str, history: list):

    recent = history[-MAX_HISTORY_MESSAGES:]

    search_query = question

    # Rewrite follow-up questions

    if recent:

        search_query = condense_chain.invoke({

            "history": recent,

            "question": question

        }).strip() or question


    # Retrieve relevant documents

    docs = retriever.invoke(search_query)

    if not docs:

        return (
            "I couldn't find relevant information in the PDF.",
            [],
            search_query
        )


    # Prepare context

    context = format_context(docs)


    # Generate answer

    answer = qa_chain.invoke({

        "context": context,

        "history": recent,

        "question": question

    })


    # Update conversation history

    history.append(HumanMessage(content=question))

    history.append(AIMessage(content=answer))


    # Extract source pages

    pages = sorted({

        d.metadata.get("page", 0) + 1

        for d in docs

    })


    return answer, pages, search_query


# --------------------------------------------------
# 8. MAIN APPLICATION
# --------------------------------------------------

def main():

    print("\n" + "=" * 60)

    print("NVIDIA RAG - OPERATING SYSTEM CHATBOT")

    print("Ask questions about your uploaded PDF.")

    print("Commands: exit, clear")

    print("=" * 60)


    history = []

    while True:

        try:

            question = input("\nYou: ").strip()

        except (EOFError, KeyboardInterrupt):

            print("\nGoodbye!")

            break


        if not question:
            continue


        if question.lower() in {"exit", "quit", "q"}:

            print("Goodbye!")

            break


        if question.lower() == "clear":

            history.clear()

            print("Conversation cleared.")

            continue


        try:

            answer, pages, search_query = chat(
                question,
                history
            )

            print("\nTutor:", answer)

            if pages:

                print(
                    "\nSources: PDF pages",
                    ", ".join(map(str, pages))
                )


        except Exception as e:

            print(f"\nError: {e}")


if __name__ == "__main__":

    main()