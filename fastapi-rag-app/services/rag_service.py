import os
from typing import Dict
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent
from langchain.agents.middleware import dynamic_prompt, ModelRequest, SummarizationMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from config import GOOGLE_API_KEY, LLM_MODEL, EMBEDDING_MODEL, STORAGE_BASE_PATH, VECTORSTORE_FOLDER

class RAGService:
    
    def __init__(self):
        self.sessions: Dict[str, dict] = {}
        
        self.llm = ChatGoogleGenerativeAI(
            model=LLM_MODEL,
            google_api_key=GOOGLE_API_KEY,
        )
        
        self.summary_llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            google_api_key=GOOGLE_API_KEY
        )
        
        self.embedding_model = GoogleGenerativeAIEmbeddings(
            model=EMBEDDING_MODEL,
            google_api_key=GOOGLE_API_KEY,
        )
    
    def create_session(self, session_id: str):
        vectorstore_path = os.path.join(STORAGE_BASE_PATH, session_id, VECTORSTORE_FOLDER)
        os.makedirs(vectorstore_path, exist_ok=True)
        
        vectorstore = Chroma(
            collection_name=f"collection_{session_id}",
            embedding_function=self.embedding_model,
            persist_directory=vectorstore_path
        )
        
        checkpointer = InMemorySaver()
        
        @dynamic_prompt
        def prompt_with_context(request: ModelRequest) -> str:
            last_query = request.state["messages"][-1].text
            retrieved_docs = vectorstore.similarity_search(last_query, k=3)
            
            if not retrieved_docs:
                return "You are a helpful assistant for question-answering tasks."
            
            docs_content = "\n\n".join(
                f"Source: {doc.metadata}\nContent: {doc.page_content}" 
                for doc in retrieved_docs
            )
            
            return (
                "You are a helpful assistant. Use the following context in your response:\n\n"
                f"{docs_content}"
            )
        
        agent = create_agent(
            self.llm,
            tools=[],
            middleware=[
                SummarizationMiddleware(
                    self.summary_llm,
                    trigger=("tokens", 400),
                    keep=("messages", 3)
                ),
                prompt_with_context,
            ],
            system_prompt="You are an assistant for question-answering tasks.",
            checkpointer=checkpointer,
        )
        
        self.sessions[session_id] = {
            "vectorstore": vectorstore,
            "agent": agent,
            "checkpointer": checkpointer,
            "thread_id": {"configurable": {"thread_id": session_id}}
        }
    
    def get_or_create_session(self, session_id: str) -> dict:
        if session_id not in self.sessions:
            self.create_session(session_id)
        return self.sessions[session_id]
    
    def add_documents_to_vectorstore(self, session_id: str, chunks):
        session = self.get_or_create_session(session_id)
        vectorstore = session["vectorstore"]
        vectorstore.add_documents(chunks)
    
    def chat(self, session_id: str, message: str) -> str:
        session = self.get_or_create_session(session_id)
        agent = session["agent"]
        thread_id = session["thread_id"]
        
        response = agent.invoke(
            {"messages": [HumanMessage(content=message)]},
            thread_id
        )
        
        return response["messages"][-1].text
    
    def delete_session(self, session_id: str):
        if session_id in self.sessions:
            del self.sessions[session_id]
