# Source Code Analyzer

Chat with any GitHub repository's code. Paste a repository URL, the app clones and indexes it, and you can ask questions such as *"What does `app.py` do?"*, *"Which models were compared in the training notebook?"* or *"What was the model's accuracy?"*. Answers come from the repository's own files.

It is a retrieval-augmented generation (RAG) app built with Flask, LangChain and Chroma.

## How it works

1. **Clone**: the repository is cloned with GitPython.
2. **Load**: code, docs, configs, metric JSON files and notebook cells (without outputs) are read. Data files, binaries, archives and files over 200 KB are skipped.
3. **Split**: files are split into chunks of 1,500 characters with a splitter suited to each file type (Python, Markdown, HTML, JS). Every chunk starts with a `File: <path>` line so the model knows where it came from.
4. **Embed and store**: chunks are embedded with the API Ninjas embeddings API (768 dimensions) and stored in a local Chroma database.
5. **Answer**: for each question, the retriever returns the chunks of any file named in the question first, then the most relevant chunks by MMR search. It searches with both your wording and the chat-history-aware rephrasing, and the LLM answers from those chunks.

## Tech stack

| Part | Used |
|---|---|
| Web app | Flask, plain HTML/CSS/JS (`templates/index.html`, `static/style.css`) |
| RAG pipeline | LangChain 0.0.249 (`ConversationalRetrievalChain`, `ConversationSummaryMemory`) |
| Vector store | Chroma 0.4.4, stored on disk |
| Embeddings | [API Ninjas](https://api-ninjas.com) `/v1/embeddings` |
| Chat model | Euri (OpenAI-compatible API), e.g. `euri-auto` or `gpt-5.4-mini` |
| Deployment | Docker, GitHub Actions, Amazon ECR, Amazon EC2 |

## Project structure

```
app.py                    Flask app: routes /, /chatbot (index a repo) and /get (ask)
store_index.py            Builds the default index (repo_index/) for one repository
src/helper.py             Repo cloning, file loading, chunking, embeddings, retriever
templates/index.html      Chat page
static/style.css          Page styles
repo_index/               Prebuilt Chroma index of the default repository
Dockerfile                Container image (gunicorn on port 8000)
.github/workflows/cicd.yaml   CI/CD: build, push to ECR, deploy to EC2
```

Repositories indexed from the web page are cloned to `repos/` and indexed in `indexes/`. Both folders are ignored by Git and Docker.

## Run locally

**1. Create an environment (Python 3.10)**

```bash
conda create -n llmapp python=3.10 -y
conda activate llmapp
pip install -r requirements.txt "numpy<2" "pydantic<2"
```

`numpy<2` and `pydantic<2` are needed by the pinned Chroma and LangChain versions.

**2. Create a `.env` file in the project folder**

```ini
EURI_API_KEY=your-euri-key
EURI_BASE_URL=https://api.euron.one/api/v1/euri
EURI_MODEL=euri-auto
ninja_api_key=your-api-ninjas-key
ninja_base_url=https://api.api-ninjas.com/v1
```

Never commit `.env`; it is already in `.gitignore`.

**3. (Optional) Rebuild the default index**

`repo_index/` is already included. To rebuild it, edit the repository URL in `store_index.py`, stop the app if it is running, then run:

```bash
python store_index.py
```

**4. Start the app**

```bash
python app.py
```

Open http://127.0.0.1:8000. Paste a GitHub URL on the left and click **Analyze repository** to index another repository, or ask about the default one straight away.

## Run with Docker

```bash
docker build -t source-code-analyzer .
```

PowerShell:

```powershell
docker run -d --name code-analyzer -p 8000:8000 `
  -v "${PWD}/.env:/app/.env:ro" `
  source-code-analyzer
```

Git Bash / Linux / macOS:

```bash
docker run -d --name code-analyzer -p 8000:8000 \
  -v "$(pwd)/.env:/app/.env:ro" \
  source-code-analyzer
```

The `.env` file is mounted at run time, so API keys are never built into the image. More commands (logs, rebuilding the index, keeping indexed repositories) are listed at the top of the `Dockerfile`.

## Deploy to AWS with GitHub Actions

Every push to `main` runs `.github/workflows/cicd.yaml`:

- **Continuous-Integration** (GitHub-hosted runner): creates the ECR repository if it does not exist, builds the Docker image and pushes it to Amazon ECR.
- **Continuous-Deployment** (self-hosted runner on EC2): pulls the new image, replaces the running container and removes old images.

### 1. AWS setup

1. Create an IAM user with the **AmazonEC2ContainerRegistryFullAccess** policy and create an access key for it.
2. Launch an Ubuntu EC2 instance (`t2.medium` or larger; Chroma needs the memory).
3. In the instance's security group, allow inbound **Custom TCP, port 8000**.

### 2. Install Docker on the EC2 instance

```bash
sudo apt-get update -y
sudo apt-get upgrade -y
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh
sudo usermod -aG docker ubuntu
newgrp docker
```

### 3. Register the EC2 instance as a self-hosted runner

In the GitHub repository: **Settings → Actions → Runners → New self-hosted runner → Linux**, then run the commands shown there on the instance. Install it as a service so it keeps running:

```bash
cd ~/actions-runner
sudo ./svc.sh install
sudo ./svc.sh start
```

### 4. Add GitHub secrets

**Settings → Secrets and variables → Actions → New repository secret**:

| Secret | Value |
|---|---|
| `AWS_ACCESS_KEY_ID` | IAM user's access key ID |
| `AWS_SECRET_ACCESS_KEY` | IAM user's secret access key |
| `AWS_DEFAULT_REGION` | e.g. `ap-south-1` |
| `ECR_REPO` | ECR repository name only, e.g. `source-code-analyzer` |
| `EURI_API_KEY` | Euri API key |
| `EURI_BASE_URL` | `https://api.euron.one/api/v1/euri` |
| `EURI_MODEL` | e.g. `euri-auto` |
| `NINJA_API_KEY` | API Ninjas key |

Enter values without quotes.

### 5. Deploy

Push to `main`, or start the workflow from **Actions → Deploy Source Code Analyzer Docker image to EC2 → Run workflow**. When both jobs pass, open `http://<EC2-public-IP>:8000`.

To check the container on the instance:

```bash
docker ps
docker logs code-analyzer --tail 50
```

## Limitations

- **No login**: anyone who can reach the server can use it and spend your API quota. Keep the address private or add authentication before sharing it.
- **One active repository**: indexing a new repository switches the chat to it for everyone using the app, and resets the chat memory.
- **API quotas**: the API Ninjas free plan allows 3,000 calls a month (about 12 calls to index this repository, 1–2 per question). Euri models have daily token limits.
- Indexing a large repository can take a few minutes; the request waits until it finishes.

## License

[MIT](LICENSE)
