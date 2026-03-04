import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load FAISS index
index = faiss.read_index("vector_index.faiss")

# Load chunks
with open("chunks.txt", "r", encoding="utf-8") as f:
    chunks = f.readlines()

print("RAG system ready!")

while True:
    query = input("\nAsk a question (or type 'exit'): ")

    if query.lower() == "exit":
        break

    # Convert query to embedding
    query_embedding = model.encode([query])

    # Search FAISS
    k = 3
    distances, indices = index.search(np.array(query_embedding), k)

    print("\nMost relevant information:\n")

    for i in indices[0]:
        print(chunks[i])
        print("-----")