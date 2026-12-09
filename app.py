import os
import re

from dotenv import load_dotenv, find_dotenv
from flask import Flask, request, jsonify, render_template
from langchain.chains import ConversationalRetrievalChain
from langchain.chat_models import ChatOpenAI
from langchain.memory import ConversationSummaryMemory
from langchain.vectorstores import Chroma

from src.helper import FileAwareRetriever, load_ninja_embedding, load_repo, repo_ingestion, text_splitter


# Initialize Flask application
app = Flask(__name__)

# Load environment variables
load_dotenv(find_dotenv())

EURI_API_KEY = os.getenv("EURI_API_KEY")
if not EURI_API_KEY or not EURI_API_KEY.strip():
    raise ValueError("EURI_API_KEY is missing from the .env file")
EURI_API_KEY = EURI_API_KEY.strip()

# Chat model endpoint (embeddings use API Ninjas, see src/helper.py)
EURI_BASE_URL = os.getenv("EURI_BASE_URL", "https://api.euron.one/api/v1/euri")

# Index built by store_index.py; used at startup if it exists
DEFAULT_INDEX_DIR = "repo_index"
# Repos indexed from the web page get their own clone and index folders
CLONES_DIR = "repos"
INDEXES_DIR = "indexes"

embeddings = load_ninja_embedding()

llm = ChatOpenAI(
    openai_api_key=EURI_API_KEY,
    openai_api_base=EURI_BASE_URL,
    model_name=os.getenv("EURI_MODEL", "gpt-5.4-mini"),
    temperature=0,
)


def build_chain(persist_directory):
    """Create a retrieval chain (with fresh memory) over a persisted Chroma index."""
    vectordb = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
    )
    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=FileAwareRetriever(vectordb=vectordb, k=6, fetch_k=30),
        memory=ConversationSummaryMemory(
            llm=llm,
            memory_key="chat_history",
            return_messages=True,
        ),
    )


def repo_slug(repo_url):
    """Turn https://github.com/owner/name(.git) into a safe folder name: owner__name."""
    path = re.sub(r"^https?://[^/]+/", "", repo_url.strip()).rstrip("/")
    path = path[:-4] if path.endswith(".git") else path
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "__", path).strip("_.")
    if not slug:
        raise ValueError("Could not read a repository name from that URL.")
    return slug


def index_repo(repo_url):
    """Clone a repo (or reuse its clone) and build its Chroma index once."""
    slug = repo_slug(repo_url)
    index_dir = os.path.join(INDEXES_DIR, slug)
    if not os.path.isdir(index_dir) or not os.listdir(index_dir):
        repo_path = repo_ingestion(repo_url, repo_path=os.path.join(CLONES_DIR, slug))
        documents = load_repo(repo_path)
        chunks = text_splitter(documents, chunk_size=1500, chunk_overlap=150)
        vectordb = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=index_dir,
        )
        vectordb.persist()
    return index_dir


# Chain currently answering questions (None until a repo is indexed)
qa = build_chain(DEFAULT_INDEX_DIR) if os.path.isdir(DEFAULT_INDEX_DIR) else None


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/chatbot", methods=["POST"])
def git_repo():
    global qa
    repo_url = request.form.get("question", "").strip()
    if not repo_url:
        return jsonify({"error": "Send a repository URL in the 'question' field."}), 400
    try:
        qa = build_chain(index_repo(repo_url))
    except Exception as error:
        return jsonify({"error": str(error)}), 500
    return jsonify({"response": repo_url})


@app.route("/get", methods=["POST"])
def chat():
    msg = request.form.get("msg", "").strip()
    if not msg:
        return "Please type a question.", 400
    if qa is None:
        return "No repository is indexed yet. Analyze a repository first.", 400
    try:
        qa.retriever.original_question = msg
        result = qa(msg)
    except Exception as error:
        return f"Error from the model: {error}", 500
    return str(result["answer"])


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
