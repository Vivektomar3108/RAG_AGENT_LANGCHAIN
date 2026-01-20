from pydantic import BaseModel
from typing import List, Optional

class ChatRequest(BaseModel):
    session_id: str
    message: str

class ChatResponse(BaseModel):
    session_id: str
    response: str
    
class UploadResponse(BaseModel):
    session_id: str
    uploaded_files: List[str]
    total_chunks: int
    
class DocumentInfo(BaseModel):
    filename: str
    size: int
    
class ListDocsResponse(BaseModel):
    session_id: str
    documents: List[DocumentInfo]
    
class DeleteResponse(BaseModel):
    session_id: str
    deleted_files: List[str]
    message: str
