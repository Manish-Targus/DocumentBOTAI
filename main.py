from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
import shutil
import os

from vector_engine import VectorEngine


app = FastAPI()

engine = VectorEngine()

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


class SearchRequest(BaseModel):
    collection: str
    query: str
    k: int = 3


@app.post("/index")

async def index_doc(file: UploadFile = File(...)):

    file_path = f"{UPLOAD_DIR}/{file.filename}"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    collection = engine.add_document(file_path)

    return {
        "message": "Document indexed",
        "collection": collection
    }


@app.post("/search")

async def search(req: SearchRequest):

    results = engine.search(
        req.collection,
        req.query,
        req.k
    )

    return {
        "results": results
    }
    
@app.post("/ask")

async def ask(req: SearchRequest):

    results = engine.ask(
        req.collection,
        req.query
    )

    return {
        "results": results
    }
     
