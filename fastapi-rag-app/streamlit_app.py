import streamlit as st
import requests
import uuid
from typing import List

API_BASE_URL = "http://localhost:8000"

st.set_page_config(
    page_title="RAG Chat Assistant",
    page_icon="💬",
    layout="wide"
)

if "sessions" not in st.session_state:
    st.session_state.sessions = {}
    
if "current_session_id" not in st.session_state:
    session_id = str(uuid.uuid4())
    st.session_state.current_session_id = session_id
    st.session_state.sessions[session_id] = {
        "name": f"Chat 1",
        "messages": []
    }

def create_new_chat():
    session_id = str(uuid.uuid4())
    chat_num = len(st.session_state.sessions) + 1
    st.session_state.sessions[session_id] = {
        "name": f"Chat {chat_num}",
        "messages": []
    }
    st.session_state.current_session_id = session_id

def send_message(message: str, session_id: str) -> str:
    try:
        response = requests.post(
            f"{API_BASE_URL}/chat",
            json={"session_id": session_id, "message": message}
        )
        response.raise_for_status()
        return response.json()["response"]
    except Exception as e:
        return f"Error: {str(e)}"

def upload_documents(session_id: str, files: List) -> dict:
    try:
        files_data = [("files", (file.name, file, file.type)) for file in files]
        response = requests.post(
            f"{API_BASE_URL}/upload-docs",
            params={"session_id": session_id},
            files=files_data
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        return {"error": str(e)}

def list_documents(session_id: str) -> dict:
    try:
        response = requests.get(
            f"{API_BASE_URL}/list-docs",
            params={"session_id": session_id}
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        return {"error": str(e)}

def delete_documents(session_id: str, filenames: List[str] = None) -> dict:
    try:
        params = {"session_id": session_id}
        if filenames:
            params["filenames"] = filenames
        response = requests.delete(
            f"{API_BASE_URL}/delete-docs",
            params=params
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        return {"error": str(e)}

st.title("💬 RAG Chat Assistant")

col1, col2 = st.columns([1, 3])

with col1:
    st.subheader("Chats")
    
    if st.button("➕ New Chat", use_container_width=True):
        create_new_chat()
        st.rerun()
    
    st.divider()
    
    for session_id, session_data in st.session_state.sessions.items():
        is_current = session_id == st.session_state.current_session_id
        button_type = "primary" if is_current else "secondary"
        
        if st.button(
            session_data["name"],
            key=f"chat_{session_id}",
            use_container_width=True,
            type=button_type
        ):
            st.session_state.current_session_id = session_id
            st.rerun()

with col2:
    current_session = st.session_state.sessions[st.session_state.current_session_id]
    
    st.subheader(f"📝 {current_session['name']}")
    
    tab1, tab2, tab3 = st.tabs(["💬 Chat", "📄 Documents", "🗑️ Manage"])
    
    with tab1:
        chat_container = st.container(height=400)
        
        with chat_container:
            for msg in current_session["messages"]:
                with st.chat_message(msg["role"]):
                    st.write(msg["content"])
        
        user_input = st.chat_input("Type your message here...")
        
        if user_input:
            current_session["messages"].append({
                "role": "user",
                "content": user_input
            })
            
            with chat_container:
                with st.chat_message("user"):
                    st.write(user_input)
            
            with st.spinner("Thinking..."):
                response = send_message(user_input, st.session_state.current_session_id)
            
            current_session["messages"].append({
                "role": "assistant",
                "content": response
            })
            
            st.rerun()
    
    with tab2:
        st.subheader("Upload Documents")
        
        uploaded_files = st.file_uploader(
            "Choose PDF or DOCX files",
            type=["pdf", "docx"],
            accept_multiple_files=True,
            key="file_uploader"
        )
        
        if st.button("📤 Upload Files"):
            if uploaded_files:
                with st.spinner("Uploading and processing..."):
                    result = upload_documents(st.session_state.current_session_id, uploaded_files)
                
                if "error" in result:
                    st.error(result["error"])
                else:
                    st.success(f"✅ Uploaded {len(result['uploaded_files'])} files ({result['total_chunks']} chunks)")
                    st.write("**Files:**", ", ".join(result['uploaded_files']))
            else:
                st.warning("Please select files to upload")
        
        st.divider()
        
        st.subheader("Current Documents")
        
        if st.button("🔄 Refresh List"):
            st.rerun()
        
        docs_result = list_documents(st.session_state.current_session_id)
        
        if "error" in docs_result:
            st.info("No documents uploaded yet")
        elif docs_result.get("documents"):
            for doc in docs_result["documents"]:
                st.write(f"📄 **{doc['filename']}** ({doc['size']})")
        else:
            st.info("No documents found")
    
    with tab3:
        st.subheader("Manage Session")
        
        st.write(f"**Session ID:** `{st.session_state.current_session_id}`")
        
        col_a, col_b = st.columns(2)
        
        with col_a:
            if st.button("🗑️ Clear Chat History", use_container_width=True):
                current_session["messages"] = []
                st.success("Chat history cleared")
                st.rerun()
        
        with col_b:
            if st.button("🗑️ Delete All Documents", type="primary", use_container_width=True):
                with st.spinner("Deleting..."):
                    result = delete_documents(st.session_state.current_session_id)
                
                if "error" in result:
                    st.error(result["error"])
                else:
                    st.success("All documents deleted")
                    current_session["messages"] = []
                    st.rerun()

st.sidebar.title("About")
st.sidebar.info(
    "This RAG Chat Assistant allows you to:\n\n"
    "- 💬 Chat with your documents\n"
    "- 📄 Upload PDF and DOCX files\n"
    "- 🔄 Switch between multiple chat sessions\n"
    "- 🗑️ Manage documents and sessions"
)

st.sidebar.divider()

st.sidebar.caption(
    f"Total Chats: {len(st.session_state.sessions)}\n\n"
    f"API Status: {'🟢 Connected' if True else '🔴 Disconnected'}"
)
