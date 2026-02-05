import os
import requests
import streamlit as st
from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

st.set_page_config(page_title="SmartDoc AI", layout="centered")
st.title("Welcome To SmartDoc AI")

VECTORSTORE_PATH = "vectorstore"
MODEL_ID = "google/flan-t5-base"  # open model, works easily


@st.cache_resource
def load_retriever():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.load_local(
        VECTORSTORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    retriever = db.as_retriever(search_kwargs={"k": 4})
    return retriever

# Checks
if not os.path.exists(VECTORSTORE_PATH):
    st.error("vectorstore not found. Put PDFs in data/uploads and run: python ingest.py")
    st.stop()

if not os.getenv("HF_TOKEN"):
    st.error("HF_TOKEN missing. Add it to .env like: HF_TOKEN=hf_xxx")
    st.stop()

retriever = load_retriever()

question = st.text_input("Ask a question from your PDFs:")

if question:
    with st.spinner("Thinking..."):
        # Get relevant documents (works across versions)
        try:
            docs = retriever.invoke(question)
        except AttributeError:
            docs = retriever.get_relevant_documents(question)

        # Build context from retrieved chunks
        context = "\n\n".join([d.page_content for d in docs])

        # Build prompt
        prompt = f"""
You are a helpful assistant.
Answer the question using ONLY the context below.
If the answer is not present in the context, say "I don't know".

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

        # Call Hugging Face Inference API (REST)
        API_URL = f"https://api-inference.huggingface.co/pipeline/text-generation/{MODEL_ID}"

        headers = {"Authorization": f"Bearer {os.getenv('HF_TOKEN')}"}
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": 300,
                "temperature": 0.2,
                "return_full_text": False
            }
        }

        response = requests.post(API_URL, headers=headers, json=payload, timeout=120)

        if response.status_code != 200:
            st.error(f"HF API error {response.status_code}: {response.text}")
        else:
            result = response.json()
            # Many models return: [{"generated_text": "..."}]
            if isinstance(result, list) and len(result) > 0 and "generated_text" in result[0]:
                st.success(result[0]["generated_text"])
            else:
                st.success(str(result))
