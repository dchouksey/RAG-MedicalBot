# chat/chat_query.py

import os
import asyncio
from dotenv import load_dotenv

from pinecone import Pinecone
from langchain_huggingface import (
    HuggingFaceEndpointEmbeddings,
    HuggingFaceEndpoint,
    ChatHuggingFace,
)
from langchain_core.prompts import PromptTemplate


# -------------------- ENV SETUP --------------------

load_dotenv()

HF_EMBED_TOKEN = os.getenv("HUGGINGFACE_API_KEY")          # embeddings
HF_LLM_TOKEN = os.getenv("HUGGINGFACE_LLM_API_KEY")        # LLM
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")

if not HF_EMBED_TOKEN:
    raise ValueError("HUGGINGFACE_API_KEY (embedding token) not set")
if not HF_LLM_TOKEN:
    raise ValueError("HUGGINGFACE_LLM_API_KEY (LLM token) not set")
if not PINECONE_API_KEY:
    raise ValueError("PINECONE_API_KEY not set")
if not PINECONE_INDEX_NAME:
    raise ValueError("PINECONE_INDEX_NAME not set")

os.environ["HUGGINGFACEHUB_API_TOKEN"] = HF_EMBED_TOKEN


# -------------------- PINECONE SETUP --------------------

pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(PINECONE_INDEX_NAME)


# -------------------- EMBEDDING MODEL (HF Endpoint) --------------------

embed_model = HuggingFaceEndpointEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
    huggingfacehub_api_token=HF_EMBED_TOKEN,
)



# -------------------- LLM (HF Endpoint) --------------------

base_llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",  # choose any chat/instruct model you like
    task="text-generation",
    max_new_tokens=512,
    temperature=0.3,
    do_sample=False,
    repetition_penalty=1.05,
    huggingfacehub_api_token=HF_LLM_TOKEN,
)

llm = ChatHuggingFace(llm=base_llm)


# -------------------- PROMPT TEMPLATE --------------------

prompt = PromptTemplate.from_template(
    """
You are a helpful healthcare assistant.
Answer the following question based only on the provided context.

Question:
{question}

Context:
{context}

If the context does not contain enough information, say you are not sure.
Include the document source if relevant in your answer.
"""
)

rag_chain = prompt | llm


# -------------------- RAG QUERY FUNCTION --------------------

async def answer_query(query: str, user_role: str):
    """
    1. Embed user query
    2. Search Pinecone
    3. Filter by user role
    4. Generate final answer using HF LLM
    """

    # 1) Embed query via HF endpoint
    emb_raw = await asyncio.to_thread(
        embed_model.embed_documents,
        [query],
    )

    # Normalize output to list
    if isinstance(emb_raw, dict) and "embeddings" in emb_raw:
        emb_list = emb_raw["embeddings"]
    else:
        emb_list = emb_raw

    if not isinstance(emb_list, list) or not emb_list:
        raise RuntimeError("Failed to get embedding from Hugging Face Endpoint")

    embedding = emb_list[0]

    # 2) Query Pinecone
    results = await asyncio.to_thread(
        index.query,
        vector=embedding,
        top_k=3,
        include_metadata=True,
    )

    filtered_contexts = []
    sources = set()

    for match in results.get("matches", []):
        metadata = match.get("metadata", {})
        if metadata.get("role") == user_role:
            text_piece = (
                metadata.get("text")
                or metadata.get("page_content")
                or ""
            )
            if text_piece:
                filtered_contexts.append(text_piece + "\n")
            if metadata.get("source"):
                sources.add(metadata["source"])

    if not filtered_contexts:
        return {"answer": "No relevant info found for this role.", "sources": []}

    docs_text = "\n".join(filtered_contexts)

    # 3) Generate answer with HF LLM
    final_answer = await asyncio.to_thread(
        rag_chain.invoke,
        {
            "question": query,
            "context": docs_text,
        },
    )

    return {
        "answer": final_answer.content,
        "sources": list(sources),
    }
