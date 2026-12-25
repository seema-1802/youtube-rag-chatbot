
import streamlit as st
import re

from youtube_transcript_api import YouTubeTranscriptApi

from sentence_transformers import SentenceTransformer

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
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

try:
    groq_key = st.secrets["GROQ_API_KEY"]

except Exception:

    st.error(
        "GROQ_API_KEY is missing. "
        "Please configure it in Streamlit Secrets."
    )

    st.stop()


# ==================================================
# STEP 3: LOAD EMBEDDING MODEL
# ==================================================

@st.cache_resource
def load_embedding_model():

    return SentenceTransformer(
        "all-MiniLM-L6-v2"
    )


embedding_model = load_embedding_model()


# ==================================================
# STEP 4: EMBEDDING WRAPPER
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
# STEP 5: LOAD GROQ LLM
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

Answer the user's question using ONLY
the provided transcript context.

Instructions:

1. Give simple and clear answers.
2. Do not invent information.
3. Do not use outside knowledge.
4. If the answer is not available in the context,
   say:

"I could not find this information in the video transcript."

5. Use bullet points when necessary.

Transcript Context:

{context}

User Question:

{question}

Answer:

""")


# ==================================================
# STEP 7: EXTRACT YOUTUBE VIDEO ID
# ==================================================

def extract_video_id(url):

    patterns = [

        r"(?:youtube\.com/watch\?.*v=)([a-zA-Z0-9_-]{11})",

        r"(?:youtu\.be/)([a-zA-Z0-9_-]{11})",

        r"(?:youtube\.com/shorts/)([a-zA-Z0-9_-]{11})",

        r"(?:youtube\.com/embed/)([a-zA-Z0-9_-]{11})"

    ]

    for pattern in patterns:

        match = re.search(pattern, url)

        if match:

            return match.group(1)

    return None


# ==================================================
# STEP 8: GET AUTOMATIC TRANSCRIPT
# ==================================================

def get_transcript(video_id):

    api = YouTubeTranscriptApi()

    transcript_list = api.fetch(
        video_id,
        languages=["en", "hi"]
    )

    transcript = " ".join(
        item.text
        for item in transcript_list
    )

    if not transcript.strip():

        raise ValueError(
            "Transcript is empty."
        )

    return transcript


# ==================================================
# STEP 9: CLEAN TRANSCRIPT
# ==================================================

def clean_transcript(transcript):

    transcript = re.sub(
        r"\s+",
        " ",
        transcript
    )

    return transcript.strip()


# ==================================================
# STEP 10: SPLIT TEXT INTO CHUNKS
# ==================================================

def split_transcript(transcript):

    text_splitter = RecursiveCharacterTextSplitter(

        chunk_size=1000,

        chunk_overlap=200,

        separators=[
            "\n\n",
            "\n",
            " ",
            ""
        ]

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

    if not clean_text:

        raise ValueError(
            "Transcript cannot be empty."
        )

    chunks = split_transcript(
        clean_text
    )

    if not chunks:

        raise ValueError(
            "No chunks created."
        )

    documents = create_documents(
        chunks
    )

    vectorstore = FAISS.from_documents(

        documents,

        langchain_embeddings

    )

    return vectorstore, len(chunks)


# ==================================================
# STEP 13: SESSION STATE
# ==================================================

if "vectorstore" not in st.session_state:

    st.session_state.vectorstore = None


if "processed" not in st.session_state:

    st.session_state.processed = False


if "video_id" not in st.session_state:

    st.session_state.video_id = None


if "chat_history" not in st.session_state:

    st.session_state.chat_history = []


if "transcript_source" not in st.session_state:

    st.session_state.transcript_source = None


# ==================================================
# STEP 14: YOUTUBE URL INPUT
# ==================================================

st.subheader("📹 Enter YouTube Video")

youtube_url = st.text_input(

    "YouTube Video URL",

    placeholder="https://www.youtube.com/watch?v=..."

)


# ==================================================
# STEP 15: MANUAL TRANSCRIPT INPUT
# ==================================================

st.subheader("📝 Manual Transcript")

st.write(
    "If automatic transcript extraction fails, "
    "paste your transcript here."
)

manual_transcript = st.text_area(

    "Paste Transcript",

    placeholder="Paste your YouTube video transcript here...",

    height=200

)


# ==================================================
# STEP 16: PROCESS VIDEO
# ==================================================

if st.button(
    "🚀 Process Video",
    use_container_width=True
):

    transcript = ""

    video_id = None

    transcript_source = None

    # Check URL

    if youtube_url.strip():

        video_id = extract_video_id(
            youtube_url.strip()
        )

        if not video_id:

            st.error(
                "Invalid YouTube URL."
            )

            st.stop()

        # Automatic transcript extraction

        try:

            with st.spinner(
                "Fetching YouTube transcript..."
            ):

                transcript = get_transcript(
                    video_id
                )

            transcript_source = "Automatic YouTube Transcript"

            st.success(
                "Automatic transcript fetched successfully!"
            )

        except Exception as e:

            st.warning(
                f"Automatic transcript failed: {e}"
            )

    # Manual transcript fallback

    if not transcript and manual_transcript.strip():

        transcript = manual_transcript.strip()

        transcript_source = "Manual Transcript"

        st.info(
            "Using manually provided transcript."
        )

    # Check transcript availability

    if not transcript:

        st.error(
            "Transcript unavailable. "
            "Enter a URL with available captions "
            "or paste a transcript manually."
        )

    else:

        # Create vector database

        try:

            with st.spinner(
                "Cleaning text, creating chunks and embeddings..."
            ):

                vectorstore, total_chunks = create_vectorstore(
                    transcript
                )

            # Save in session

            st.session_state.vectorstore = vectorstore

            st.session_state.video_id = video_id

            st.session_state.processed = True

            st.session_state.transcript_source = transcript_source

            st.session_state.chat_history = []

            st.success(
                "✅ Video processed successfully!"
            )

            st.write(
                f"Transcript source: {transcript_source}"
            )

            st.write(
                f"Total chunks created: {total_chunks}"
            )

        except Exception as e:

            st.error(
                f"Vector database error: {e}"
            )


# ==================================================
# STEP 17: QUESTION ANSWERING
# ==================================================

if st.session_state.processed:

    st.divider()

    st.subheader(
        "💬 Ask Questions About Your Video"
    )

    st.caption(
        f"Transcript source: {st.session_state.transcript_source}"
    )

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
                    "Searching transcript and generating answer..."
                ):

                    # RETRIEVER

                    retriever = (

                        st.session_state.vectorstore

                        .as_retriever(

                            search_kwargs={

                                "k": 5

                            }

                        )

                    )

                    # RETRIEVE DOCUMENTS

                    docs = retriever.invoke(
                        question
                    )

                    # CREATE CONTEXT

                    context = "\n\n".join(

                        doc.page_content

                        for doc in docs

                    )

                    # PROMPT

                    messages = prompt.invoke({

                        "context": context,

                        "question": question

                    })

                    # GROQ RESPONSE

                    response = llm.invoke(
                        messages
                    )

                    answer = response.content

                    # SAVE CHAT HISTORY

                    st.session_state.chat_history.append({

                        "question": question,

                        "answer": answer,

                        "sources": docs

                    })

            except Exception as e:

                st.error(
                    f"Question answering error: {e}"
                )


# ==================================================
# STEP 18: DISPLAY CHAT HISTORY
# ==================================================

if st.session_state.chat_history:

    st.divider()

    st.subheader(
        "📚 Chat History"
    )

    for i, chat in enumerate(
        st.session_state.chat_history
    ):

        with st.chat_message("user"):

            st.write(
                chat["question"]
            )

        with st.chat_message("assistant"):

            st.write(
                chat["answer"]
            )

            with st.expander(
                "View retrieved transcript chunks"
            ):

                for doc in chat["sources"]:

                    st.write(
                        f"Chunk {doc.metadata['chunk_id']}"
                    )

                    st.write(
                        doc.page_content
                    )

                    st.divider()


# ==================================================
# STEP 19: CLEAR CHAT
# ==================================================

if st.session_state.processed:

    if st.button(
        "🗑️ Clear Chat History"
    ):

        st.session_state.chat_history = []

        st.success(
            "Chat history cleared!"
        )
