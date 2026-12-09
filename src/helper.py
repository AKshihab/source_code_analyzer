"""Repository loading, code-aware chunking, embeddings and retrieval helpers."""

import json
from itertools import zip_longest
import os
import re
import time
from pathlib import Path
from typing import Any, List, Optional, Union

import requests
from dotenv import load_dotenv
from git import InvalidGitRepositoryError, Repo
from langchain.embeddings import OpenAIEmbeddings
from langchain.embeddings.base import Embeddings
from langchain.schema import BaseRetriever, Document
from langchain.text_splitter import Language, RecursiveCharacterTextSplitter


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def repo_ingestion(
    repo_url: str, repo_path: Union[str, Path] = "repo"
) -> str:
    """Clone a repo, or reuse the same existing clone; return its absolute path.

    Relative destinations are resolved from the current working directory.
    Pass the returned path to ``load_repo`` to avoid loading another folder.
    Existing nonempty folders are never overwritten.
    """
    repo_url = repo_url.strip()
    if not repo_url:
        raise ValueError("repo_url must not be empty.")

    destination = Path(repo_path).expanduser().resolve()
    if destination.exists():
        if not destination.is_dir():
            raise NotADirectoryError(f"Repository path is not a folder: {destination}")
        if any(destination.iterdir()):
            try:
                with Repo(str(destination)) as repository:
                    origins = (
                        list(repository.remotes.origin.urls)
                        if "origin" in repository.remotes
                        else []
                    )
            except InvalidGitRepositoryError as error:
                raise ValueError(
                    f"Folder is nonempty and is not a Git repository: {destination}. "
                    "Choose a different repo_path."
                ) from error

            expected_url = repo_url.replace("\\", "/").rstrip("/").removesuffix(".git")
            if not any(
                url.replace("\\", "/").rstrip("/").removesuffix(".git") == expected_url
                for url in origins
            ):
                raise ValueError(
                    f"A different repository already exists at {destination}. "
                    "Choose a different repo_path."
                )
            return str(destination)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with Repo.clone_from(repo_url, to_path=str(destination)):
        pass
    return str(destination)


# Text files worth indexing; data, binaries and archives are skipped.
INDEXED_SUFFIXES = {
    ".py", ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".cfg", ".ini",
    ".html", ".css", ".js", ".sql", ".sh", ".ipynb",
}
SKIPPED_DIRS = {
    ".git", "__pycache__", "node_modules", ".venv", "venv", "env",
    ".ipynb_checkpoints", ".mypy_cache", ".pytest_cache", "dist", "build",
}
MAX_FILE_BYTES = 200_000


def notebook_to_text(path: Path) -> str:
    """Return a notebook's code and markdown cells as text, without outputs.

    Cells are written in the ``# %%`` percent format, so the Python splitter
    can chunk them. Empty or unreadable notebooks give an empty string.
    """
    try:
        notebook = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except (json.JSONDecodeError, ValueError):
        return ""

    parts = []
    for cell in notebook.get("cells", []):
        source = cell.get("source", "")
        source = "".join(source) if isinstance(source, list) else str(source)
        if not source.strip():
            continue
        if cell.get("cell_type") == "markdown":
            commented = "\n".join(f"# {line}" for line in source.splitlines())
            parts.append(f"# %% [markdown]\n{commented}")
        elif cell.get("cell_type") == "code":
            parts.append(f"# %%\n{source}")
    return "\n\n".join(parts).strip()


def load_repo(repo_path: Union[str, Path]) -> List[Document]:
    """Load the repository's text files (code, configs, docs, metric JSON).

    Each document records ``file_path``, its path relative to the repo root.
    Large files, minified files and skipped folders are left out.
    """
    root = Path(repo_path).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Repository folder does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Repository path is not a folder: {root}")

    documents = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIPPED_DIRS]
        for name in sorted(filenames):
            path = Path(dirpath) / name
            suffix = path.suffix.lower()
            if suffix not in INDEXED_SUFFIXES or ".min." in name:
                continue
            if suffix == ".ipynb":
                # Size is checked after outputs are stripped
                text = notebook_to_text(path)
            elif path.stat().st_size > MAX_FILE_BYTES:
                continue
            else:
                text = path.read_text(encoding="utf-8", errors="ignore").strip()
            if not text or len(text) > MAX_FILE_BYTES:
                continue
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": str(path),
                        "file_path": path.relative_to(root).as_posix(),
                    },
                )
            )

    if not documents:
        raise ValueError(
            f"No text files were loaded from {root}. "
            "Pass the repository path returned by repo_ingestion()."
        )
    return documents


SPLITTER_LANGUAGES = {
    ".py": Language.PYTHON,
    ".ipynb": Language.PYTHON,
    ".md": Language.MARKDOWN,
    ".html": Language.HTML,
    ".js": Language.JS,
}


def text_splitter(
    documents: List[Document], chunk_size: int = 1500, chunk_overlap: int = 150
) -> List[Document]:
    """Split documents with a splitter suited to each file type.

    Every chunk starts with a ``File: <path>`` line so that both the embedding
    and the LLM know which file the text came from.
    """
    if chunk_size <= 0 or not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= chunk_overlap < chunk_size.")

    generic = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    splitters = {
        suffix: RecursiveCharacterTextSplitter.from_language(
            language=language, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        for suffix, language in SPLITTER_LANGUAGES.items()
    }

    chunks = []
    for document in documents:
        file_path = document.metadata.get("file_path") or document.metadata.get("source", "")
        splitter = splitters.get(Path(file_path).suffix.lower(), generic)
        for chunk in splitter.split_documents([document]):
            chunk.page_content = f"File: {file_path}\n\n{chunk.page_content}"
            chunks.append(chunk)
    return chunks

def load_embedding(
    euri_api_key: Optional[str] = None,
    model: str = "text-embedding-3-small",
    base_url: str = "https://api.euron.one/api/v1/euri",
) -> OpenAIEmbeddings:
    """Configure Euri embeddings for the project's pinned LangChain version.

    Use an explicit key or EURI_API_KEY from the environment/project .env.
    This constructs the client; embedding requests happen when it is used.
    """
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = euri_api_key if euri_api_key is not None else os.getenv("EURI_API_KEY")
    if not api_key or not api_key.strip():
        raise ValueError("Set EURI_API_KEY in .env or pass euri_api_key explicitly.")

    return OpenAIEmbeddings(
        openai_api_key=api_key.strip(),
        openai_api_base=base_url,
        model=model,
        disallowed_special=(),
        model_kwargs={"encoding_format": "float"},
    )


class NinjaEmbeddings(Embeddings):
    """Embeddings from API Ninjas (POST /embeddings, 768 dimensions).

    Texts are sent in batches, so indexing a repo takes few API calls.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.api-ninjas.com/v1",
        batch_size: int = 20,
        timeout: int = 60,
        max_retries: int = 3,
    ):
        self.api_key = api_key.strip()
        self.url = base_url.strip().rstrip("/") + "/embeddings"
        self.batch_size = batch_size
        self.timeout = timeout
        self.max_retries = max_retries

    def _embed_batch(self, texts: List[str]) -> List[List[float]]:
        for attempt in range(self.max_retries):
            response = requests.post(
                self.url,
                headers={"X-Api-Key": self.api_key},
                json={"text": texts},
                timeout=self.timeout,
            )
            if response.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            if not response.ok:
                raise RuntimeError(
                    f"API Ninjas embeddings failed ({response.status_code}): {response.text[:300]}"
                )
            vectors = response.json()["embeddings"]
            # A single text may come back as one flat vector
            if vectors and not isinstance(vectors[0], list):
                vectors = [vectors]
            if len(vectors) != len(texts):
                raise RuntimeError(
                    f"API Ninjas returned {len(vectors)} vectors for {len(texts)} texts."
                )
            return vectors
        raise RuntimeError("API Ninjas embeddings failed after retries.")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        vectors = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(self._embed_batch(texts[start:start + self.batch_size]))
        return vectors

    def embed_query(self, text: str) -> List[float]:
        return self._embed_batch([text])[0]


def load_ninja_embedding(
    api_key: Optional[str] = None, base_url: Optional[str] = None
) -> NinjaEmbeddings:
    """Configure API Ninjas embeddings from ninja_api_key / ninja_base_url in .env."""
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = api_key if api_key is not None else os.getenv("ninja_api_key")
    if not api_key or not api_key.strip():
        raise ValueError("Set ninja_api_key in .env or pass api_key explicitly.")
    base_url = base_url or os.getenv("ninja_base_url") or "https://api.api-ninjas.com/v1"
    return NinjaEmbeddings(api_key=api_key, base_url=base_url)


FILE_NAME_PATTERN = re.compile(
    r"[\w./\-]+\.(?:py|ipynb|md|txt|json|ya?ml|toml|cfg|ini|html|css|js|sql|sh)\b",
    re.IGNORECASE,
)


class FileAwareRetriever(BaseRetriever):
    """MMR retriever that also returns the chunks of files named in the question.

    Embeddings alone often miss a file asked about by name ("what is in
    app.py?"), so chunks of a named file are put first.
    """

    vectordb: Any
    k: int = 6
    fetch_k: int = 30
    chunks_per_file: int = 4
    # The user's own wording. The chain rephrases questions using the chat
    # history, which can drop key words, so both versions are searched.
    original_question: Optional[str] = None

    class Config:
        arbitrary_types_allowed = True

    def _indexed_paths(self) -> List[str]:
        metadatas = self.vectordb.get(include=["metadatas"])["metadatas"]
        return sorted({m["file_path"] for m in metadatas if m and m.get("file_path")})

    def _named_files(self, query: str) -> List[str]:
        names = [n.replace("\\", "/").lstrip("./").lower() for n in FILE_NAME_PATTERN.findall(query)]
        if not names:
            return []
        paths = self._indexed_paths()
        found = []
        for name in names:
            exact = [p for p in paths if p.lower() == name]
            # "helper.py" also matches "src/helper.py" when there is no exact match
            found.extend(exact or [p for p in paths if p.lower().endswith("/" + name)])
        return list(dict.fromkeys(found))

    def _file_chunks(self, file_path: str) -> List[Document]:
        result = self.vectordb.get(
            where={"file_path": file_path}, include=["documents", "metadatas"]
        )
        documents = [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(result["documents"], result["metadatas"])
        ]
        return documents[: self.chunks_per_file]

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> List[Document]:
        queries = [query]
        if self.original_question and self.original_question.strip() != query.strip():
            queries.append(self.original_question)

        documents = []
        for file_path in self._named_files(" ".join(queries)):
            documents.extend(self._file_chunks(file_path))

        # Take results from each query in turn so both get a fair share
        results = [
            self.vectordb.max_marginal_relevance_search(q, k=self.k, fetch_k=self.fetch_k)
            for q in queries
        ]
        for group in zip_longest(*results):
            documents.extend(doc for doc in group if doc is not None)

        unique = list({doc.page_content: doc for doc in documents}.values())
        return unique[: self.k + self.chunks_per_file]

    async def _aget_relevant_documents(self, query: str, *, run_manager=None) -> List[Document]:
        return self._get_relevant_documents(query)
