import os
import chromadb
from google import genai

STORAGE_MODE = os.environ.get("STORAGE_MODE", "local").lower()
def get_api_key() -> str:
    key_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "api_key.txt")
    if os.path.exists(key_file):
        with open(key_file, "r", encoding="utf-8") as f:
            key = f.read().strip()
            if key:
                return key
    return os.environ.get("GEMINI_API_KEY", "")

ai_client = genai.Client(api_key=get_api_key())

def get_collection():
    if STORAGE_MODE == "cloud":
        client = chromadb.HttpClient(
            host=os.environ.get("CHROMA_HOST", "localhost"),
            port=int(os.environ.get("CHROMA_PORT", 8000))
        )
    else:
        client = chromadb.PersistentClient(path="./chroma_db")

    return client.get_or_create_collection(name="medical_consultations")

def embed_texts(texts: list[str]) -> list[list[float]]:
    resp = ai_client.models.embed_content(
        model="gemini-embedding-001",
        contents=texts
    )
    return [e.values for e in resp.embeddings]

def store_chunks(chunks: list[str], patient_id: str = "patient_001"):
    collection = get_collection()
    embeddings = embed_texts(chunks)
    ids = [f"{patient_id}_chunk_{i}" for i in range(len(chunks))]
    metadatas = [{"patient_id": patient_id, "chunk_index": i} for i in range(len(chunks))]

    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas
    )

def query_consultation(question: str, patient_id: str = "patient_001", top_k: int = 3) -> list[str]:
    collection = get_collection()
    q_embedding = embed_texts([question])[0]

    results = collection.query(
        query_embeddings=[q_embedding],
        n_results=top_k,
        where={"patient_id": patient_id}
    )
    return results["documents"][0] if results["documents"] else []
