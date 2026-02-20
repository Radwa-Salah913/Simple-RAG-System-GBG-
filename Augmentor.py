from Retriever import Retriever
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

class Augmentor:
    def __init__(self):
        retr = Retriever()
        self.chunks = retr.load_and_process_documents()
        self.embed_model, self.vectore_store = retr.create_embeddings_and_store(self.chunks)

    def retrieve_relevant_chunks(self, query, top_k=3):

        relevant_docs = self.vectore_store.similarity_search(query, k=top_k)

        relevant_chunks = [doc.page_content for doc in relevant_docs]
        return relevant_chunks