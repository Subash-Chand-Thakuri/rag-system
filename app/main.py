from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
from app.core.rag_engine import rag_engine
import shutil
import os

app = FastAPI(title="RAG System API")

class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    answer: str

@app.on_event("startup")
async def startup_event():
    # Attempt to load the DB on startup
    rag_engine.load_db()

@app.post("/query", response_model=QueryResponse)
async def ask_question(request: QueryRequest):
    try:
        answer = rag_engine.query(request.question)
        return QueryResponse(answer=answer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ingest")
async def ingest_data():
    try:
        rag_engine.ingest_documents()
        return {"message": "Documents ingested successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    try:
        file_path = f"data/{file.filename}"
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        return {"message": f"File {file.filename} uploaded successfully. Call /ingest to process it."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
