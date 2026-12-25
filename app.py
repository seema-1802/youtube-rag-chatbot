
import streamlit as st
import re
import os
import json

from youtube_transcript_api import YouTubeTranscriptApi

from sentence_transformers import SentenceTransformer

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.vectorstores import FAISS

from langchain_core.prompts import ChatPromptTemplate

from langchain_groq import ChatGroq


# ==================================================
# STEP 1: PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="YouTube RAG Chatbot",
    page_icon="🎥",
    layout="wide"
)

st.title("🎥 YouTube RAG Chatbot")

st.write(
    "Ask questions about any YouTube video using RAG."
)

st.divider()


# ==================================================
# STEP 2: GROQ API KEY
# ==================================================

groq_key = st.secrets.get("GROQ_API_KEY")

if not groq_key:

    st.error("GROQ_API_KEY is not configured.")

    st.stop()


# ==================================================
# STEP 3: LOAD EMBEDDING MODEL
# ==================================================

@st.cache_resource
def load_embedding_model():

    model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    return model


embedding_model = load_embedding_model()


# ==================================================
# STEP 4: SENTENCE TRANSFORMER WRAPPER
# ==================================================

class SentenceTransformerEmbeddings(Embeddings):

    def embed_documents(self, texts):

        embeddings = embedding_model.encode(
            texts,
            convert_to_numpy=True
        )

        return embeddings.tolist()


    def embed_query(self, text):

        embedding = embedding_model.encode(
            [text],
            convert_to_numpy=True
        )[0]

        return embedding.tolist()


langchain_embeddings = SentenceTransformerEmbeddings()


# ==================================================
# STEP 5: GROQ LLM
# ==================================================

@st.cache_resource
def load_llm():

    return ChatGroq(

        model="openai/gpt-oss-20b",

        temperature=0,

        api_key=groq_key

    )


llm = load_llm()


# ==================================================
# STEP 6: PROMPT TEMPLATE
# ==================================================

prompt = ChatPromptTemplate.from_template("""

You are a helpful YouTube video question-answering assistant.

Answer the user's question using ONLY the
provided transcript context.

Rules:

1. Give simple and clear answers.
2. Do not invent information.
3. If the answer is unavailable in the context,
   say:

   I could not find this information
   in the video transcript.

4. Use bullet points when necessary.

Context:

{context}

Question:

{question}

Answer:

""")


# ==================================================
# STEP 7: EXTRACT VIDEO ID
# ==================================================

def extract_video_id(url):

    patterns = [

        r"(?:youtube\.com/watch\?.*v=)([a-zA-Z0-9_-]{11})",

        r"(?:youtu\.be/)([a-zA-Z0-9_-]{11})",

        r"(?:youtube\.com/shorts/)([a-zA-Z0-9_-]{11})",

        r"(?:youtube\.com/embed/)([a-zA-Z0-9_-]{11})"

    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            url
        )

        if match:

            return match.group(1)

    return None


# ==================================================
# STEP 8: GET YOUTUBE TRANSCRIPT
# ==================================================

def get_transcript(video_id):

    api = YouTubeTranscriptApi()

    try:

        transcript_list = api.fetch(
            video_id,
            languages=["en", "hi"]
        )

        transcript = " ".join(
            snippet.text
            for snippet in transcript_list
        )

        if not transcript.strip():

            raise ValueError("Empty transcript.")

        return transcript

    except Exception as e:

        raise RuntimeError(
            f"Transcript retrieval failed: {str(e)}"
        )


# ==================================================
# STEP 9: CLEAN TRANSCRIPT
# ==================================================

def clean_transcript(transcript):

    transcript = re.sub(
        r"\s+",
        " ",
        transcript
    )

    transcript = transcript.strip()

    return transcript


# ==================================================
# STEP 10: TEXT CHUNKING
# ==================================================

def split_transcript(transcript):

    text_splitter = RecursiveCharacterTextSplitter(

        chunk_size=1000,

        chunk_overlap=200,

        separators=["\n\n", "\n", " ", ""]

    )

    chunks = text_splitter.split_text(
        transcript
    )

    return chunks


# ==================================================
# STEP 11: CREATE DOCUMENTS
# ==================================================

def create_documents(chunks):

    documents = []

    for i, chunk in enumerate(chunks):

        document = Document(

            page_content=chunk,

            metadata={

                "chunk_id": i

            }

        )

        documents.append(document)

    return documents


# ==================================================
# STEP 12: CREATE FAISS VECTOR DATABASE
# ==================================================

def create_vectorstore(transcript):

    clean_text = clean_transcript(
        transcript
    )

    chunks = split_transcript(
        clean_text
    )

    if not chunks:

        raise ValueError("No text chunks generated.")

    documents = create_documents(
        chunks
    )

    vectorstore = FAISS.from_documents(

        documents,

        langchain_embeddings

    )

    return vectorstore


# ==================================================
# STEP 13: SAVE FAISS DATABASE
# ==================================================

def save_vectorstore(vectorstore, video_id):

    os.makedirs(
        "vector_db",
        exist_ok=True
    )

    save_path = f"vector_db/{video_id}"

    vectorstore.save_local(
        save_path
    )

    return save_path


# ==================================================
# STEP 14: LOAD FAISS DATABASE
# ==================================================

def load_vectorstore(video_id):

    save_path = f"vector_db/{video_id}"

    vectorstore = FAISS.load_local(

        save_path,

        langchain_embeddings,

        allow_dangerous_deserialization=True

    )

    return vectorstore


# ==================================================
# STEP 15: STREAMLIT SESSION STATE
# ==================================================

if "vectorstore" not in st.session_state:

    st.session_state.vectorstore = None


if "processed" not in st.session_state:

    st.session_state.processed = False


if "video_id" not in st.session_state:

    st.session_state.video_id = None


if "chat_history" not in st.session_state:

    st.session_state.chat_history = []


# ==================================================
# STEP 16: VIDEO INPUT
# ==================================================

youtube_url = st.text_input(

    "Enter YouTube Video URL",

    placeholder="https://www.youtube.com/watch?v=..."

)


# ==================================================
# STEP 17: MANUAL TRANSCRIPT FALLBACK
# ==================================================

manual_transcript = st.text_area(

    "Or paste transcript manually",

    placeholder="Paste your video transcript here...",

    height=150

)


# ==================================================
# STEP 18: PROCESS VIDEO
# ==================================================

if st.button(
    "🚀 Process Video",
    use_container_width=True
):

    transcript = ""

    video_id = None

    if youtube_url.strip():

        video_id = extract_video_id(
            youtube_url
        )

        if not video_id:

            st.error("Invalid YouTube URL.")

            st.stop()

        try:

            with st.spinner(
                "Fetching YouTube transcript..."
            ):

                transcript = get_transcript(
                    video_id
                )

            st.success(
                "YouTube transcript fetched successfully!"
            )

        except Exception as e:

            st.warning(
                f"Automatic transcript failed: {e}"
            )

    # Manual transcript fallback

    if not transcript and manual_transcript.strip():

        transcript = manual_transcript.strip()

        st.info(
            "Using manually provided transcript."
        )

    if not transcript:

        st.error(
            "Transcript unavailable. "
            "Please paste a transcript manually."
        )

        st.stop()

    # Create vector database

    try:

        with st.spinner(
            "Creating embeddings and FAISS database..."
        ):

            vectorstore = create_vectorstore(
                transcript
            )

            st.session_state.vectorstore = vectorstore

            st.session_state.video_id = video_id

            st.session_state.processed = True

            st.session_state.chat_history = []

            # Save database when a video ID exists

            if video_id:

                save_vectorstore(
                    vectorstore,
                    video_id
                )

        st.success(
            "✅ Video processed successfully!"
        )

    except Exception as e:

        st.error(
            f"Processing error: {e}"
        )


# ==================================================
# STEP 19: LOAD EXISTING DATABASE
# ==================================================

with st.expander("Load existing FAISS database"):

    load_video_id = st.text_input(
        "Enter previously processed Video ID"
    )

    if st.button("Load Database"):

        try:

            vectorstore = load_vectorstore(
                load_video_id
            )

            st.session_state.vectorstore = vectorstore

            st.session_state.video_id = load_video_id

            st.session_state.processed = True

            st.session_state.chat_history = []

            st.success("Database loaded successfully!")

        except Exception as e:

            st.error(
                f"Database loading failed: {e}"
            )


# ==================================================
# STEP 20: QUESTION ANSWERING
# ==================================================

if st.session_state.processed:

    st.divider()

    st.subheader("💬 Ask Questions About Your Video")

    question = st.text_input(

        "Enter your question",

        placeholder="What is this video about?"

    )

    if st.button(
        "Ask Question",
        use_container_width=True
    ):

        if not question.strip():

            st.warning(
                "Please enter a question."
            )

        else:

            try:

                with st.spinner(
                    "Searching transcript..."
                ):

                    # Retriever

                    retriever = (

                        st.session_state.vectorstore

                        .as_retriever(

                            search_kwargs={

                                "k": 5

                            }

                        )

                    )

                    # Retrieve relevant documents

                    docs = retriever.invoke(
                        question
                    )

                    # Create context

                    context = "\n\n".join(

                        doc.page_content

                        for doc in docs

                    )

                    # Prompt

                    messages = prompt.invoke({

                        "context": context,

                        "question": question

                    })

                    # Generate answer

                    response = llm.invoke(
                        messages
                    )

                    answer = response.content

                    # Store history

                    st.session_state.chat_history.append({

                        "question": question,

                        "answer": answer

                    })

            except Exception as e:

                st.error(
                    f"Question answering error: {e}"
                )


# ==================================================
# STEP 21: DISPLAY CHAT HISTORY
# ==================================================

if st.session_state.chat_history:

    st.divider()

    st.subheader("📚 Conversation History")

    for chat in st.session_state.chat_history:

        with st.chat_message("user"):

            st.write(
                chat["question"]
            )

        with st.chat_message("assistant"):

            st.write(
                chat["answer"]
            )


# ==================================================
# STEP 22: CLEAR CHAT
# ==================================================

if st.session_state.processed:

    if st.button("🗑️ Clear Chat History"):

        st.session_state.chat_history = []

        st.success(
            "Chat history cleared!"
        )
