import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

class Retriever:
    def __init__(self):
        self.BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        self.file_path = os.path.join(self.BASE_DIR, "assets", "arabic.txt")
        self.chunk_size = 500
        self.chunk_overlap = 100


    def load_and_process_documents(self):
        loader = TextLoader( self.file_path, encoding="utf-8")
        documents = loader.load()

        # split documents into chunks.
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", " "]
        )
        chunks = splitter.split_documents(documents)
        print("number of chunks: ",len(chunks))
        return chunks
    

    def create_embeddings_and_store(self, chunks):
        # create embeddings for chunks.
        embed_model = HuggingFaceEmbeddings(
                                model_name="BAAI/bge-m3",
                                encode_kwargs={"normalize_embeddings": True}
        )

        # store chunks in a vector database.
        persist_path = os.path.join(self.BASE_DIR, "assets", "chroma_db")

        if os.path.exists(persist_path):
            vectore_store = Chroma(
                persist_directory=persist_path,
                embedding_function=embed_model
            )
        else:
            vectore_store = Chroma.from_documents(
                chunks,
                embed_model,
                persist_directory=persist_path
            )

        print("Total docs in DB:", vectore_store._collection.count())
        print("Original chunks:", len(chunks))

        #vectore_store.persist()
        return embed_model, vectore_store