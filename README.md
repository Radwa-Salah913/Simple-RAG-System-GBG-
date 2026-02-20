# Simple RAG System
This repository contains a simple implementation of a Retrieval-Augmented Generation (RAG) system.

## Overview
The RAG system consists of two main components:
1. **Retriever**: This component is responsible for retrieving relevant documents or information based on a given query. 
   - use **RecursiveCharacterTextSplitter** to split the documents into smaller chunks.
   - use **Chroma** as the vector store to save the document chunks and their embeddings locally in the path **/assets/chroma_db**.
   - use **BAAI/bge-m3 model"** as the embedding model.


2. **Augmentor**: This component calculated the relevance score between the retrieved documents and the query, and then selects the most relevant documents to augment the query before generating a response.
    - use **CosineSimilarity** to calculate the relevance score between the retrieved documents and the query, by default it used in chroma_DB .
    - use **TOP_k** equal **3** to select the most relevant documents to augment the query.


3. **Generator**: This component generates a response based on the augmented query and the retrieved documents.
    - use **Gemini-2.5-flash** as a llm to generate a response based on the augmented query.



## installation
To install the required dependencies, you can use the following command:
```bash 
pip install -r requirements.txt
```

## Usage
To use the RAG system, you can use the following code snippet:
```bash
streamlit run app.py
```  
