import os
import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions
from dotenv import load_dotenv; load_dotenv()

class VectorStore:
    def __init__(self):
        persist_directory = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        # Türce dillerine uygun olması için paraphrase-multilingual-MiniLM-L12-v2 tercih edilebilir.
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="paraphrase-multilingual-MiniLM-L12-v2"
        )
        
        self.resume_collection = self.client.get_or_create_collection(
            name="resumes", 
            embedding_function=self.embedding_fn
        )
        
        self.job_collection = self.client.get_or_create_collection(
            name="job_postings",
            embedding_function=self.embedding_fn
        )

    def add_resume(self, resume_id, text, metadata=None):
        self.resume_collection.add(
            documents=[text],
            metadatas=[metadata or {}],
            ids=[resume_id]
        )

    def add_job_posting(self, job_id, text, metadata=None):
        self.job_collection.add(
            documents=[text],
            metadatas=[metadata or {}],
            ids=[job_id]
        )
        
    def search_jobs(self, query_text, n_results=3):
        results = self.job_collection.query(
            query_texts=[query_text],
            n_results=n_results
        )
        return results

    def get_all_jobs(self):
        return self.job_collection.get()
