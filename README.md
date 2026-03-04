# AI Smoking Cessation Assistant (RAG)

This project implements a Retrieval-Augmented Generation (RAG) system
that retrieves medical guidance from smoking cessation clinical documents.

## Features

- PDF medical document processing
- Text chunking
- Sentence embeddings
- FAISS vector database
- Semantic search

## Architecture

PDF Documents
↓
Text Extraction
↓
Chunking
↓
Embedding Generation
↓
FAISS Vector Database
↓
Semantic Retrieval

## Example Question

What treatments help people quit smoking?

## Tech Stack

Python  
SentenceTransformers  
FAISS  
PyPDF2
