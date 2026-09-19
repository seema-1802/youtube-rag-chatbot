import streamlit as st
import re
import os
import numpy as np

from youtube_transcript_api import YouTubeTranscriptApi

from sentence_transformers import SentenceTransformer

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq


# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="YouTube RAG Chatbot",
    page_icon="🎥",
    layout="wide"
)

st.title("🎥 YouTube RAG Chatbot")
st.write(
    "Ask questions about any YouTube video using RAG."
)


# --------------------------------------------------
# GROQ API KEY
# --------------------------------------------------

groq_key = st.secrets.get("GROQ_API_KEY")

if not groq_key:
    st.error("GROQ_API_KEY is not configured.")
    st.stop()


# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

@st.cache_resource
def load_embedding_model():

    return SentenceTransformer(
        "all-MiniLM-L6-v2"
    )


embedding_model = load_embedding_model()


# --------------------------------------------------
# SENTENCE TRANSFORMER WRAPPER
# --------------------------------------------------

class SentenceTransformerEmbeddings(Embeddings):

    def embed_documents(self, texts):

        return embedding_model.encode(
            texts
        ).tolist()

    def embed_query(self, text):

        return embedding_model.encode(
            [text]
        )[0].tolist()


langchain_embeddings = SentenceTransformerEmbeddings()


# --------------------------------------------------
# GROQ LLM
# --------------------------------------------------

@st.cache_resource
def load_llm():

    return ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0,
        api_key=groq_key
    )


llm = load_llm()


# --------------------------------------------------
# PROMPT
# --------------------------------------------------

prompt = ChatPromptTemplate.from_template("""

You are a helpful YouTube video question-answering assistant.

Answer the user's question using ONLY
the provided transcript context.

If the answer is not present in the context,
say:

"I could not find this information in the video transcript."

Give a clear and simple answer.

Context:
{context}

Question:
{question}

Answer:

""")


# --------------------------------------------------
# EXTRACT VIDEO ID
# --------------------------------------------------

def extract_video_id(url):

    patterns = [
        r"(?:v=)([^&]+)",
        r"(?:youtu\.be/)([^?]+)",
        r"(?:youtube\.com/shorts/)([^?]+)"
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            url
        )

        if match:
            return match.group(1)

    return None


# --------------------------------------------------
# GET TRANSCRIPT
# --------------------------------------------------

def get_transcript(video_id):

    api = YouTubeTranscriptApi()

    try:

        transcript_list = api.fetch(
            video_id,
            languages=["en"]
        )

    except Exception:

        # Try Hindi if English is unavailable
        transcript_list = api.fetch(
            video_id,
            languages=["hi"]
        )

    transcript = " ".join(
        chunk.text
        for chunk in transcript_list
    )

    return transcript


# --------------------------------------------------
# BUILD VECTOR DATABASE
# --------------------------------------------------

def create_vectorstore(transcript):

    # Clean text
    clean_text = re.sub(
        r"\s+",
        " ",
        transcript
    ).strip()


    # Chunking
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_text(
        clean_text
    )


    # Documents
    documents = [
        Document(page_content=chunk)
        for chunk in chunks
    ]


    # FAISS
    vectorstore = FAISS.from_documents(
        documents,
        langchain_embeddings
    )

    return vectorstore


# --------------------------------------------------
# PROCESS VIDEO BUTTON
# --------------------------------------------------

youtube_url = st.text_input(
    "YouTube Video URL",
    placeholder="Paste YouTube URL here..."
)


if st.button("Process Video"):

    if not youtube_url:

        st.warning(
            "Please enter a YouTube URL."
        )

    else:

        video_id = extract_video_id(
            youtube_url
        )

        if not video_id:

            st.error(
                "Invalid YouTube URL."
            )

        else:

            with st.spinner(
                "Fetching transcript and creating vector database..."
            ):

                try:

                    transcript = get_transcript(
                        video_id
                    )

                    vectorstore = create_vectorstore(
                        transcript
                    )

                    st.session_state.vectorstore = vectorstore
                    st.session_state.video_id = video_id
                    st.session_state.processed = True

                    st.success(
                        "✅ Video processed successfully!"
                    )

                except Exception as e:

                    st.error(
                        f"Transcript error: {e}"
                    )


# --------------------------------------------------
# QUESTION ANSWERING
# --------------------------------------------------

if st.session_state.get(
    "processed",
    False
):

    st.divider()

    st.subheader(
        "💬 Ask a question"
    )

    question = st.text_input(
        "Your question",
        placeholder="What is this video about?"
    )


    if st.button("Ask"):

        if not question:

            st.warning(
                "Please enter a question."
            )

        else:

            with st.spinner(
                "Finding the answer..."
            ):

                retriever = (
                    st.session_state
                    .vectorstore
                    .as_retriever(
                        search_kwargs={
                            "k": 5
                        }
                    )
                )


                docs = retriever.invoke(
                    question
                )


                context = "\n\n".join(
                    doc.page_content
                    for doc in docs
                )


                messages = prompt.invoke({
                    "context": context,
                    "question": question
                })


                response = llm.invoke(
                    messages
                )


                st.subheader(
                    "🤖 Answer"
                )

                st.write(
                    response.content
                )