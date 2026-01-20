import os
from dotenv import load_dotenv

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "AIzaSyDObs3zWRYjeVwEc-pxVenOAkY0K6gDkGo")
LLM_MODEL = "gemini-2.0-flash"
EMBEDDING_MODEL = "models/text-embedding-004"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

STORAGE_BASE_PATH = "./storage"
DOCS_FOLDER = "docs"
VECTORSTORE_FOLDER = "vectorstores"
