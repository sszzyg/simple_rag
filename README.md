# Simple RAG Knowledge Base (LLM-only, no vectors)

Supports Moonshot (Kimi), DeepSeek, and OpenAI via a simple `PROVIDER` switch in `.env`.

This is the simplest possible RAG system for the 6 provided documents (Euro NCAP and CA test protocols).

## Features
- **Pure LLM-based retrieval**: No embeddings, no vector database (Chroma, FAISS, etc.), no LangChain/LlamaIndex.
- Documents are chunked simply.
- For each query, the LLM itself selects the most relevant chunks and then answers using only those.
- Two-stage process keeps prompts short and cheap.

## Setup
1. Install dependencies (using Tsinghua mirror for faster download in China):
   ```bash
   pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
   ```
   (Alternative Alibaba mirror: `-i https://mirrors.aliyun.com/pypi/simple`)

2. Set your API key (supports Moonshot / DeepSeek / OpenAI):

   **Option A: Moonshot (Kimi) - Recommended**
   - Get API key: https://platform.moonshot.cn/
   - `.env`:
     ```
     PROVIDER=moonshot
     API_KEY=sk-你的Kimi密钥
     MODEL=moonshot-v1-32k
     ```

   **Option B: DeepSeek**
   - Get API key: https://platform.deepseek.com/
   - `.env`:
     ```
     PROVIDER=deepseek
     API_KEY=sk-你的DeepSeek密钥
     MODEL=deepseek-chat
     ```

   **Option C: OpenAI**
   - `.env`:
     ```
     PROVIDER=openai
     API_KEY=sk-...
     MODEL=gpt-4o-mini
     BASE_URL=https://api.openai.com/v1
     ```

   The system automatically retries on rate limit / overload errors up to 3 times.

Retrieval uses LLM to pick relevant chunks. For specific questions it uses keyword matching; for broad requests like "总结文档" (summarize) it automatically selects representative chunks from each document so you always get a useful answer.

## Usage

### Option 1: Web UI (Recommended)
```bash
streamlit run web_rag.py
```
Then open the browser at the URL shown (usually http://localhost:8501).  
The page shows:
- A clear "最终回答" section with the synthesized response from the LLM.
- An expandable "参考片段" section listing the exact chunks used (with source file names).
- The answer is always generated first; if the model returns nothing, a friendly message is shown.

### Option 2: Command Line
```bash
python simple_rag.py "What are the test conditions for low ambient light?"
```
streamlit run web_rag.py
Or with Chinese:
```bash
python simple_rag.py "低环境光条件下的测试要求是什么？"
```

The CLI and Web UI both support Kimi and OpenAI seamlessly via the same `.env` settings.

The CLI will:
1. Load and chunk all 6 .md documents.
2. Use LLM to retrieve relevant chunks for your question.
3. Answer based strictly on the retrieved content, with citations.

## How it works (the "RAG" part)
- **Chunking**: Documents split into ~1500 char overlapping chunks.
- **Retrieval**: LLM sees a list of chunk summaries (ID + source + preview) and picks the best ones for the query.
- **Generation**: LLM is given the full text of selected chunks + your question and must answer accurately, citing chunk IDs.

This demonstrates RAG without any traditional retrieval components — the LLM does everything.