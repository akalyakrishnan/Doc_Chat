from utils.loader import load_documents
from utils.embedding import create_vectorstore

documents = load_documents()

create_vectorstore(documents)

print("FAISS Vector DB Created Successfully")