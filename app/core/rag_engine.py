import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http import models
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA
from dotenv import load_dotenv

load_dotenv()

class RAGEngine:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'}
        )
        self.qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
        self.collection_name = os.getenv("QDRANT_COLLECTION_NAME", "documents")
        self.client = QdrantClient(url=self.qdrant_url)
        
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            temperature=0.7,
            google_api_key=os.getenv("GOOGLE_API_KEY")
        )
        self.vector_db = None
        self.qa_chain = None

    def _ensure_collection(self):
        """Ensures the Qdrant collection exists with the correct schema."""
        try:
            collections = self.client.get_collections().collections
            exists = any(c.name == self.collection_name for c in collections)
            
            if not exists:
                print(f"Creating collection: {self.collection_name}")
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=384, # all-MiniLM-L6-v2 dimension
                        distance=models.Distance.COSINE
                    )
                )
        except Exception as e:
            print(f"Error checking/creating collection: {e}")

    def ingest_documents(self, data_path: str = "data"):
        # 1. Load documents
        loader = DirectoryLoader(data_path, glob="**/*.txt", loader_cls=TextLoader)
        documents = loader.load()

        # 2. Split text
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = text_splitter.split_documents(documents)

        # 3. Ensure Collection and Create Vector DB
        self._ensure_collection()
        
        self.vector_db = QdrantVectorStore.from_documents(
            chunks,
            self.embeddings,
            url=self.qdrant_url,
            collection_name=self.collection_name,
        )
        print(f"Ingested {len(chunks)} chunks into Qdrant collection '{self.collection_name}'")
        # Reload chain to use new data
        self.load_db()

    def load_db(self):
        try:
            # Check if collection exists
            self.client.get_collection(self.collection_name)
            
            self.vector_db = QdrantVectorStore(
                client=self.client,
                collection_name=self.collection_name,
                embedding=self.embeddings,
            )
            self.qa_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=self.vector_db.as_retriever()
            )
            return True
        except Exception as e:
            # Don't print error if it's just a 404 (means not ingested yet)
            if "404" not in str(e):
                print(f"Failed to load collection: {e}")
            return False

    def query(self, user_query: str):
        if not self.qa_chain:
            if not self.load_db():
                return "The knowledge base is empty. Please ingest documents first."
        
        response = self.qa_chain.invoke({"query": user_query})
        return response["result"]

# Singleton instance
rag_engine = RAGEngine()
