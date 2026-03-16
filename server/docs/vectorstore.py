# docs/vectorstore.py

import os
import asyncio
from pathlib import Path
from dotenv import load_dotenv
from tqdm.auto import tqdm

from pinecone import Pinecone, ServerlessSpec
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters.character import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEndpointEmbeddings


# -------------------- ENV SETUP --------------------
load_dotenv()

HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACE_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")

if not HUGGINGFACE_API_KEY:
    raise ValueError("HUGGINGFACE_API_KEY not found in .env")
if not PINECONE_API_KEY:
    raise ValueError("PINECONE_API_KEY not found in .env")
if not PINECONE_INDEX_NAME:
    raise ValueError("PINECONE_INDEX_NAME not found in .env")

# For some HF tools that read this env var
os.environ["HUGGINGFACEHUB_API_TOKEN"] = HUGGINGFACE_API_KEY


# -------------------- UPLOAD DIRECTORY --------------------
UPLOAD_DIR = "./uploaded_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)


# -------------------- PINECONE SETUP --------------------
pc = Pinecone(api_key=PINECONE_API_KEY)

# create index if not exists
if PINECONE_INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=PINECONE_INDEX_NAME,
        dimension=384,  # MiniLM embedding size
        metric="dotproduct",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1",
        ),
    )

# connect to index
index = pc.Index(PINECONE_INDEX_NAME)


# -------------------- VECTORSTORE LOADER --------------------
async def load_vectorstore(uploaded_files, role: str, doc_id: str):
    """
    Uploads uploaded PDF files to Pinecone using Hugging Face embeddings
    """

    embed_model = HuggingFaceEndpointEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
    huggingfacehub_api_token=HUGGINGFACE_API_KEY,
)


    for file in uploaded_files:
        # Save PDF locally
        save_path = Path(UPLOAD_DIR) / file.filename
        with open(save_path, "wb") as f:
            f.write(await file.read())

        # Load PDF
        loader = PyPDFLoader(str(save_path))
        documents = loader.load()

        # Split text
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
        )
        chunks = splitter.split_documents(documents)

        texts = [chunk.page_content for chunk in chunks]
        ids = [f"{doc_id}-{i}" for i in range(len(chunks))]
        metadatas = [
            {
                "source": file.filename,
                "doc_id": doc_id,
                "role": role,
                "page": chunk.metadata.get("page", 0),
                "text": chunk.page_content,
            }
            for chunk in chunks
        ]

        print(f"Embedding {len(texts)} chunks...")
        # Embed texts via HF endpoint
        emb_raw = await asyncio.to_thread(
            embed_model.embed_documents,
            texts,
        )

        # Normalize output: dict({"embeddings": [...]}) or list
        if isinstance(emb_raw, dict) and "embeddings" in emb_raw:
            embeddings = emb_raw["embeddings"]
        else:
            embeddings = emb_raw

        # Filter out any invalid embeddings
        valid_vectors = []
        for i, emb in enumerate(embeddings):
            if not isinstance(emb, (list, tuple)):
                print(f" Skipping chunk {i} due to invalid embedding")
                continue
            valid_vectors.append((ids[i], emb, metadatas[i]))

        if not valid_vectors:
            print(f" No valid embeddings for file {file.filename}, skipping upload.")
            continue

        print("Uploading to Pinecone...")
        with tqdm(total=len(valid_vectors), desc="Upserting to Pinecone"):
            index.upsert(vectors=valid_vectors)

        print(f"Upload complete for {file.filename}")
