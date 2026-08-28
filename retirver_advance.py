import os
from typing import List, Any
from dotenv import load_dotenv

from pydantic import BaseModel, Field
from crewai.tools import BaseTool

# LangChain and VectorStore imports
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

# Retriever imports
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain_community.retrievers import BM25Retriever

# Load environment variables
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY environment variable not found. Please set it in .env")

# Initialize LLM and Embeddings for LangChain
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=api_key)
embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=api_key)

# ---------------------------------------------------------
# Helper to set up a sample vector store
# ---------------------------------------------------------
def setup_sample_vector_store() -> Chroma:
    """Creates a sample vector store for demonstration purposes."""
    docs = [
        Document(page_content="CrewAI is an innovative framework for orchestrating autonomous AI agents."),
        Document(page_content="LangChain provides excellent abstractions for LLMs, chains, and retrievers."),
        Document(page_content="Multi-query retriever generates alternative queries to improve search recall."),
        Document(page_content="Contextual compression extracts only the relevant information from documents."),
        Document(page_content="Ensemble retriever combines BM25 and vector store for better accuracy.")
    ]
    vectorstore = Chroma.from_documents(docs, embeddings)
    return vectorstore

# ---------------------------------------------------------
# 1. Multi-Query Retriever Tool
# ---------------------------------------------------------
class RetrieverInput(BaseModel):
    query: str = Field(..., description="The search query to retrieve information for.")

class MultiQueryRetrieverTool(BaseTool):
    name: str = "Multi-Query Retriever Tool"
    description: str = "Use this tool to search for information. It automatically generates multiple alternative queries to maximize recall."
    args_schema: type[BaseModel] = RetrieverInput
    vectorstore: Any = None
    
    def __init__(self, vectorstore: Chroma):
        super().__init__()
        self.vectorstore = vectorstore
        
    def _run(self, query: str) -> str:
        retriever = MultiQueryRetriever.from_llm(
            retriever=self.vectorstore.as_retriever(),
            llm=llm
        )
        docs = retriever.invoke(query)
        return "\n\n".join([doc.page_content for doc in docs]) if docs else "No relevant information found."


# ---------------------------------------------------------
# 2. Contextual Compression Retriever Tool
# ---------------------------------------------------------
class ContextualCompressionTool(BaseTool):
    name: str = "Contextual Compression Retriever Tool"
    description: str = "Use this tool to search for specific facts. It compresses retrieved documents to only return highly relevant information."
    args_schema: type[BaseModel] = RetrieverInput
    vectorstore: Any = None
    
    def __init__(self, vectorstore: Chroma):
        super().__init__()
        self.vectorstore = vectorstore
        
    def _run(self, query: str) -> str:
        compressor = LLMChainExtractor.from_llm(llm)
        compression_retriever = ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=self.vectorstore.as_retriever()
        )
        docs = compression_retriever.invoke(query)
        return "\n\n".join([doc.page_content for doc in docs]) if docs else "No relevant information found."

# ---------------------------------------------------------
# 3. Ensemble Retriever Tool (BM25 + VectorStore)
# ---------------------------------------------------------
class EnsembleRetrieverTool(BaseTool):
    name: str = "Ensemble Retriever Tool"
    description: str = "Use this tool to search using both keyword matching (BM25) and semantic similarity. Best for complex queries."
    args_schema: type[BaseModel] = RetrieverInput
    bm25_retriever: Any = None
    vectorstore: Any = None
    
    def __init__(self, documents: List[Document], vectorstore: Chroma):
        super().__init__()
        self.bm25_retriever = BM25Retriever.from_documents(documents)
        self.bm25_retriever.k = 2
        self.vectorstore = vectorstore
        
    def _run(self, query: str) -> str:
        ensemble_retriever = EnsembleRetriever(
            retrievers=[self.bm25_retriever, self.vectorstore.as_retriever(search_kwargs={"k": 2})],
            weights=[0.5, 0.5]
        )
        docs = ensemble_retriever.invoke(query)
        return "\n\n".join([doc.page_content for doc in docs]) if docs else "No relevant information found."


# ---------------------------------------------------------
# Execution and Verification
# ---------------------------------------------------------
if __name__ == "__main__":
    print("Setting up sample vector store and documents...")
    sample_docs = [
        Document(page_content="CrewAI is an innovative framework for orchestrating autonomous AI agents."),
        Document(page_content="LangChain provides excellent abstractions for LLMs, chains, and retrievers."),
        Document(page_content="Multi-query retriever generates alternative queries to improve search recall."),
        Document(page_content="Contextual compression extracts only the relevant information from documents."),
        Document(page_content="Ensemble retriever combines BM25 and vector store for better accuracy.")
    ]
    vs = Chroma.from_documents(sample_docs, embeddings)
    
    test_query = "What is the benefit of ensemble retrieval?"
    
    print(f"\n--- Query: '{test_query}' ---")
    
    print("\n--- Testing Multi-Query Retriever Tool ---")
    mq_tool = MultiQueryRetrieverTool(vectorstore=vs)
    print(mq_tool._run(test_query))
    
    print("\n--- Testing Contextual Compression Retriever Tool ---")
    cc_tool = ContextualCompressionTool(vectorstore=vs)
    print(cc_tool._run(test_query))
    
    print("\n--- Testing Ensemble Retriever Tool ---")
    en_tool = EnsembleRetrieverTool(documents=sample_docs, vectorstore=vs)
    print(en_tool._run(test_query))
