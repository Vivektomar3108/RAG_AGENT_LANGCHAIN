from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Optional
from models import (
    ChatRequest, 
    ChatResponse, 
    UploadResponse, 
    ListDocsResponse, 
    DeleteResponse,
    DocumentInfo
)
from services.rag_service import RAGService
from services.document_service import DocumentService

app = FastAPI(title="RAG Chat API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rag_service = RAGService()

@app.get("/")
def root():
    return {
        "message": "RAG Chat API",
        "endpoints": ["/chat", "/upload-docs", "/list-docs", "/delete-docs"]
    }

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    try:
        response = rag_service.chat(request.session_id, request.message)
        return ChatResponse(
            session_id=request.session_id,
            response=response
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload-docs", response_model=UploadResponse)
def upload_docs(session_id: str, files: List[UploadFile] = File(...)):
    try:
        doc_service = DocumentService(session_id)
        uploaded_files = []
        
        for file in files:
            if not file.filename.endswith(('.pdf', '.docx')):
                raise HTTPException(
                    status_code=400, 
                    detail=f"Unsupported file type: {file.filename}. Only PDF and DOCX allowed."
                )
            
            file_content = file.file.read()
            doc_service.save_uploaded_file(file.filename, file_content)
            uploaded_files.append(file.filename)
        
        documents = doc_service.load_documents()
        chunks = doc_service.split_documents(documents)
        
        rag_service.add_documents_to_vectorstore(session_id, chunks)
        
        return UploadResponse(
            session_id=session_id,
            uploaded_files=uploaded_files,
            total_chunks=len(chunks)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/list-docs", response_model=ListDocsResponse)
def list_docs(session_id: str):
    try:
        doc_service = DocumentService(session_id)
        docs = doc_service.list_documents()
        
        return ListDocsResponse(
            session_id=session_id,
            documents=[DocumentInfo(**doc) for doc in docs]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/delete-docs", response_model=DeleteResponse)
def delete_docs(session_id: str, filenames: Optional[List[str]] = None):
    try:
        doc_service = DocumentService(session_id)
        deleted_files = doc_service.delete_documents(filenames)
        
        if filenames is None:
            doc_service.delete_session()
            rag_service.delete_session(session_id)
            message = "All documents and session deleted"
        else:
            message = f"Deleted {len(deleted_files)} document(s)"
        
        return DeleteResponse(
            session_id=session_id,
            deleted_files=deleted_files,
            message=message
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
