import os
import shutil
from typing import List
from pathlib import Path
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import CHUNK_SIZE, CHUNK_OVERLAP, STORAGE_BASE_PATH, DOCS_FOLDER

class DocumentService:
    
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.docs_path = os.path.join(STORAGE_BASE_PATH, session_id, DOCS_FOLDER)
        os.makedirs(self.docs_path, exist_ok=True)
    
    def save_uploaded_file(self, filename: str, file_content: bytes) -> str:
        file_path = os.path.join(self.docs_path, filename)
        with open(file_path, "wb") as f:
            f.write(file_content)
        return file_path
    
    def load_documents(self) -> List[Document]:
        documents = []
        
        if not os.path.exists(self.docs_path):
            return documents
        
        for filename in os.listdir(self.docs_path):
            file_path = os.path.join(self.docs_path, filename)
            
            if filename.endswith('.pdf'):
                loader = PyPDFLoader(file_path)
            elif filename.endswith('.docx'):
                loader = Docx2txtLoader(file_path)
            else:
                continue
            
            documents.extend(loader.load())
        
        return documents
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
        return text_splitter.split_documents(documents)
    
    def list_documents(self) -> List[dict]:
        if not os.path.exists(self.docs_path):
            return []
        
        docs = []
        for filename in os.listdir(self.docs_path):
            file_path = os.path.join(self.docs_path, filename)
            if os.path.isfile(file_path):
                docs.append({
                    "filename": filename,
                    "size": os.path.getsize(file_path)
                })
        return docs
    
    def delete_documents(self, filenames: List[str] = None) -> List[str]:
        if not os.path.exists(self.docs_path):
            return []
        
        deleted = []
        
        if filenames is None:
            for filename in os.listdir(self.docs_path):
                file_path = os.path.join(self.docs_path, filename)
                if os.path.isfile(file_path):
                    os.remove(file_path)
                    deleted.append(filename)
        else:
            for filename in filenames:
                file_path = os.path.join(self.docs_path, filename)
                if os.path.exists(file_path):
                    os.remove(file_path)
                    deleted.append(filename)
        
        return deleted
    
    def delete_session(self):
        session_path = os.path.join(STORAGE_BASE_PATH, self.session_id)
        if os.path.exists(session_path):
            shutil.rmtree(session_path)
