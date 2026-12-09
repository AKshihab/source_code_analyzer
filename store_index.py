import os
import shutil

from dotenv import load_dotenv, find_dotenv
from langchain.vectorstores import Chroma
from src.helper import (
    load_ninja_embedding,
    repo_ingestion,
    load_repo,
    text_splitter,
)

load_dotenv(find_dotenv())

url = "https://github.com/AKshihab/drinks-quality-prediction-system1"
# Reuses the existing clone in repo/ (clones it if the folder is missing)
repo_path = repo_ingestion(url, repo_path="repo/")

persist_directory = "repo_index"

documents = load_repo(repo_path)
text_chunks = text_splitter(
    documents, chunk_size=1500, chunk_overlap=150
)
print(f"Loaded {len(documents)} files -> {len(text_chunks)} chunks")
embeddings = load_ninja_embedding()

# Start from an empty index so old chunks are not mixed with new ones
if os.path.isdir(persist_directory):
    shutil.rmtree(persist_directory)

vectordb = Chroma.from_documents(
    documents=text_chunks,
    embedding=embeddings,
    persist_directory=persist_directory,
)
vectordb.persist()