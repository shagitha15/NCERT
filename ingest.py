import os
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

docs = []

for file in os.listdir("data"):
    if file.endswith(".pdf"):
        path = f"data/{file}"
        try:
            loader = PyMuPDFLoader(path)
            docs.extend(loader.load())
            print(f"Loaded: {file}")
        except Exception as e:
            print(f"Skipped: {file}")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_documents(docs)

embeddings = OllamaEmbeddings(model="nomic-embed-text")

vectorstore = FAISS.from_documents(chunks, embeddings)

vectorstore.save_local("vector_db")

print("Vector DB created successfully")