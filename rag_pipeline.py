import os
import PyPDF2
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

pdf_folder = "pdfs"
all_text = ""

# -------- Extract text from PDFs --------
for file_name in os.listdir(pdf_folder):
    if file_name.endswith(".pdf"):
        with open(os.path.join(pdf_folder, file_name), "rb") as file:
            reader = PyPDF2.PdfReader(file)

            for page in reader.pages:
                text = page.extract_text()
                if text:
                    all_text += text + "\n"


# -------- Split text into chunks --------
def split_text(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


chunks = split_text(all_text)

print("Total chunks:", len(chunks))


# -------- Create embeddings --------
model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(chunks)


# -------- Store embeddings in FAISS --------
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(np.array(embeddings))

print("Vector database created with", index.ntotal, "chunks")

# -------- Save FAISS index --------
faiss.write_index(index, "vector_index.faiss")

# -------- Save chunks --------
with open("chunks.txt", "w", encoding="utf-8") as f:
    for chunk in chunks:
        f.write(chunk.replace("\n", " ") + "\n")

print("Index and chunks saved.")