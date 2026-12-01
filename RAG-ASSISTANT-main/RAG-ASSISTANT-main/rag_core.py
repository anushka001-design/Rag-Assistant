# rag_core.py
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# Load environment variables from .env file
load_dotenv()

def initialize_rag():
    """
    This function sets up the entire RAG pipeline.
    We run this once when the app starts so we don't have to reload the database every time.
    """
    print("[LOAD] Loading documents from 'docs' folder...")
    # 1. LOAD: Read all PDFs in the 'docs' folder
    loader = PyPDFDirectoryLoader("./docs")
    documents = loader.load()
    
    if not documents:
        raise ValueError("No PDFs found in the 'docs' folder! Please add some.")

    print("[SPLIT] Splitting documents into smaller chunks...")
    # 2. SPLIT: Break documents into smaller pieces (chunks). 
    # LLMs have a limit on how much text they can read at once.
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(documents)

    print("[EMBED] Creating embeddings and saving to ChromaDB...")
    # 3. EMBED & STORE: 
    # We use HuggingFace's 'all-MiniLM-L6-v2' to turn text into numbers (vectors).
    # ChromaDB stores these vectors so we can search them quickly.
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
    
    # Create a retriever. k=3 means it will fetch the top 3 most relevant chunks.
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    print("[LLM] Initializing Groq LLM...")
    # 4. LLM SETUP: Initialize the Groq model (Llama 3 is fast and great for RAG)
    llm = ChatGroq(groq_api_key=os.getenv("GROQ_API_KEY"), model_name="llama-3.1-8b-instant")

    # 5. PROMPT TEMPLATE: Instruct the AI on how to behave
    # We specifically ask it to cite sources, matching your resume bullet point!
    system_prompt = (
        "You are an internal knowledge assistant for a banking/ERP company. "
        "Use the following pieces of retrieved context to answer the question. "
        "If you don't know the answer, say that you don't know. "
        "Always cite the source document name and chunk context in your answer. "
        "\n\n"
        "{context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    # 6. CHAIN CREATION: Combine the LLM, Prompt, and Retriever
    # create_stuff_documents_chain passes the retrieved docs into the prompt
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    
    # create_retrieval_chain fetches the docs first, then passes them to the QA chain
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    print("[OK] RAG Pipeline initialized successfully!")
    return rag_chain

# We will call this function from our FastAPI backend
rag_pipeline = initialize_rag()