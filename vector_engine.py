import os
from sentence_transformers import SentenceTransformer
from pymilvus import (
    connections,
    FieldSchema,
    CollectionSchema,
    DataType,
    Collection,
    utility
)
from PyPDF2 import PdfReader
from docx import Document
from transformers import pipeline

def ask(self, collection_name, question):

    docs = self.search(collection_name, question, k=3)

    context = "\n".join(docs)

    prompt = f"""
You are a helpful assistant.

Use the context below to answer the question.

Context:
{context}

Question:
{question}

Answer:
"""

    response = llm(
        prompt,
        max_new_tokens=200,
        temperature=0.2
    )

    return response[0]["generated_text"]


def load_document(file_path):

    # PDF
    if file_path.endswith(".pdf"):

        reader = PdfReader(file_path)
        text = ""

        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"

        return text


    # DOCX
    elif file_path.endswith(".docx"):

        doc = Document(file_path)
        text = "\n".join([p.text for p in doc.paragraphs])

        return text


    # TXT
    elif file_path.endswith(".txt"):

        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()


    else:
        raise ValueError("Unsupported file format")
def chunk_text(text, chunk_size=800, overlap=150):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size
        chunk = text[start:end]

        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks

MILVUS_URI = os.getenv("MILVUS_URI", "http://192.168.1.245:19530")

class VectorEngine:

    def __init__(self):
        llm = pipeline(
                        "text-generation",
                        model="Qwen/Qwen2.5-1.5B-Instruct",
                        device_map="auto"
                    )
        connections.connect(
            alias="default",
            host=MILVUS_URI.split(":")[1].strip("/").strip("/"),
            port=MILVUS_URI.split(":")[2]
        )

        self.model = SentenceTransformer(
            "nvidia/llama-nemotron-embed-1b-v2",
            trust_remote_code=True  )

    def create_collection(self, name):

        if utility.has_collection(name):
            return Collection(name)

        fields = [
            FieldSchema(
                name="id",
                dtype=DataType.INT64,
                is_primary=True,
                auto_id=True
            ),
            FieldSchema(
                name="embedding",
                dtype=DataType.FLOAT_VECTOR,
                dim=1024
            ),
            FieldSchema(
                name="content",
                dtype=DataType.VARCHAR,
                max_length=5000
            )
        ]

        schema = CollectionSchema(fields)

        collection = Collection(
            name=name,
            schema=schema
        )

        index_params = {
            "index_type": "IVF_FLAT",
            "metric_type": "L2",
            "params": {"nlist": 128}
        }

        collection.create_index(
            field_name="embedding",
            index_params=index_params
        )

        return collection

    def add_document(self, file_path):

        text = load_document(file_path)

        chunks = chunk_text(text)

        embeddings = self.model.encode(chunks).tolist()

        # collection name = file name
        collection_name = file_path.split("/")[-1].replace(".", "_")

        collection = self.create_collection(collection_name)

        collection.insert([
            embeddings,
            chunks
        ])

        collection.flush()

        return collection_name

    def search(self, collection_name, query, k=3):

        collection = Collection(collection_name)

        collection.load()

        query_vector = self.model.encode(query).tolist()

        search_params = {
            "metric_type": "L2",
            "params": {"nprobe": 10}
        }

        results = collection.search(
            data=[query_vector],
            anns_field="embedding",
            param=search_params,
            limit=k,
            output_fields=["content"]
        )

        matches = []

        for hits in results:
            for hit in hits:
                matches.append(hit.entity.get("content"))

        return matches