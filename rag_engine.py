import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

def process_pdf_to_vectorstore(file_path: str):
    """ Loads a local PDF, applies text splitting, and indexes vectors inside FAISS. """
    try:
        # 1. Parse text fields out of the local PDF
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        
        if not documents:
            raise ValueError("The uploaded PDF appears to be empty or unscannable.")
        
        # 2. Extract context using a balanced overlapping configuration
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=700, 
            chunk_overlap=120
        )
        chunks = text_splitter.split_documents(documents)
        
        # 3. Request Google Embeddings using the active models/gemini-embedding-001 model
        embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
        
        # 4. Generate local FAISS Vector database architecture
        vectorstore = FAISS.from_documents(chunks, embeddings)
        return vectorstore
    except Exception as e:
        raise RuntimeError(f"Failed to generate vector index: {str(e)}")

def search_vectorstore(vectorstore, query: str, k: int = 3) -> str:
    """ Performs similarity search on FAISS vectorstore and returns combined text context. """
    if not vectorstore:
        return ""
    try:
        docs = vectorstore.similarity_search(query, k=k)
        return "\n\n".join([d.page_content for d in docs])
    except Exception as e:
        print(f"Error during similarity search: {e}")
        return ""
