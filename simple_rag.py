import os
import glob
import sys
import time
import re
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError

load_dotenv()

CHUNK_SIZE = 1500
OVERLAP = 200
MAX_RELEVANT_CHUNKS = 8
MAX_RETRIES = 3
RETRY_DELAY = 2  # seconds

def call_with_retry(client, **kwargs):
    """Call Kimi API with simple retry on rate limit / overload."""
    for attempt in range(MAX_RETRIES):
        try:
            return client.chat.completions.create(**kwargs)
        except RateLimitError as e:
            if attempt == MAX_RETRIES - 1:
                raise
            wait = RETRY_DELAY * (attempt + 1)
            print(f"Rate limited / overloaded, retrying in {wait}s... (attempt {attempt+1}/{MAX_RETRIES})")
            time.sleep(wait)
    raise RuntimeError("Max retries exceeded")

# Provider selection: moonshot (Kimi) or deepseek
PROVIDER = os.getenv("PROVIDER", "moonshot").lower()

if PROVIDER == "deepseek":
    BASE_URL = os.getenv("BASE_URL", "https://api.deepseek.com")
    MODEL = os.getenv("MODEL", "deepseek-chat")
elif PROVIDER == "moonshot":
    BASE_URL = os.getenv("BASE_URL", "https://api.moonshot.cn/v1")
    MODEL = os.getenv("MODEL", "moonshot-v1-32k")
else:
    BASE_URL = os.getenv("BASE_URL", "https://api.moonshot.cn/v1")
    MODEL = os.getenv("MODEL", "moonshot-v1-32k")

API_KEY = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")


def load_documents():
    docs = []
    for md_file in sorted(glob.glob("*.md")):
        with open(md_file, "r", encoding="utf-8") as f:
            content = f.read().strip()
        if content:
            docs.append({"source": md_file, "content": content})
    return docs


def chunk_documents(docs):
    chunks = []
    chunk_id = 0
    for doc in docs:
        text = doc["content"]
        start = 0
        while start < len(text):
            end = min(start + CHUNK_SIZE, len(text))
            chunk_text = text[start:end]
            chunks.append({
                "id": chunk_id,
                "source": doc["source"],
                "content": chunk_text,
                "preview": chunk_text[:200].replace("\n", " ") + "..."
            })
            chunk_id += 1
            start += CHUNK_SIZE - OVERLAP
    return chunks


def select_relevant_chunks(query, chunks, client):
    # Stage 1: LLM selects relevant chunk IDs from previews only
    summary_lines = [
        f"[{c['id']}] {c['source']} | {c['preview']}"
        for c in chunks
    ]
    summaries = "\n".join(summary_lines)

    selection_prompt = f"""You are an expert retriever for automotive safety test protocols.
Select up to {MAX_RELEVANT_CHUNKS} most relevant chunk IDs for the question below.
Return ONLY comma-separated integers (example: 3,17,42). If nothing is relevant, return an empty string.

Question: {query}

Chunks:
{summaries}
"""
    resp = call_with_retry(
        client,
        model=MODEL,
        messages=[{"role": "user", "content": selection_prompt}],
        max_tokens=100,
        temperature=0.0
    )
    ids_str = resp.choices[0].message.content.strip()

    # Robust parsing: extract all integers anywhere in the response
    selected_ids = [int(x) for x in re.findall(r'\b(\d+)\b', ids_str)]

    q_lower = query.lower()  # always needed for fallbacks

    if not selected_ids:
        print(f"[DEBUG] LLM returned no usable IDs. Raw output: {ids_str[:200]}")

        # Fallback 1: keyword match (good for specific questions)
        scored = []
        for c in chunks:
            score = sum(1 for word in q_lower.split() if word in c["preview"].lower())
            if score > 0:
                scored.append((score, c))
        scored.sort(key=lambda x: x[0], reverse=True)  # sort only by score
        selected_ids = [c["id"] for _, c in scored[:MAX_RELEVANT_CHUNKS]]

    # Fallback 2: summary / broad query → pick representative chunks from each document
    if not selected_ids:
        summary_keywords = ["总结", "summary", "概述", "overview", "全部", "整体", "文档", "协议", "内容", "全文"]
        if any(kw in q_lower for kw in summary_keywords):
            # Pick first chunk from each source (gives good coverage for summarization)
            seen_sources = {}
            for c in chunks:
                if c["source"] not in seen_sources:
                    seen_sources[c["source"]] = c["id"]
            selected_ids = list(seen_sources.values())[:MAX_RELEVANT_CHUNKS]

    # Last resort: just take the first few chunks so we always have something to answer with
    if not selected_ids:
        selected_ids = [c["id"] for c in chunks[:MAX_RELEVANT_CHUNKS]]

    # Return in the order of selected_ids (best first)
    id_to_chunk = {c["id"]: c for c in chunks}
    return [id_to_chunk[i] for i in selected_ids[:MAX_RELEVANT_CHUNKS] if i in id_to_chunk]


def answer_with_chunks(query, selected_chunks, client):
    if not selected_chunks:
        return "No relevant information found in the knowledge base."

    context = "\n\n".join(
        f"=== CHUNK {c['id']} (from {c['source']}) ===\n{c['content']}"
        for c in selected_chunks
    )

    is_summary = any(kw in query.lower() for kw in ["总结", "summary", "概述", "overview", "全部", "整体"])

    if is_summary:
        answer_prompt = f"""You are an expert analyst of Euro NCAP and CA automotive safety test protocols.
Provide a clear, structured summary of the key points from the selected chunks below.
Organize the summary by document/source when possible. Highlight important test conditions, speeds, procedures, and requirements.
Cite the chunk IDs you used.

Chunks:
{context}

User request: {query}
"""
    else:
        answer_prompt = f"""You are a precise assistant for Euro NCAP and CA automotive testing protocols.
Answer the question using ONLY the information in the provided chunks below.
If the answer cannot be found in the chunks, say "The provided documents do not contain this information."
Always cite the chunk IDs you used (e.g. "According to Chunk 23...").

Chunks:
{context}

Question: {query}
"""
    resp = call_with_retry(
        client,
        model=MODEL,
        messages=[{"role": "user", "content": answer_prompt}],
        max_tokens=2000 if is_summary else 1200,
        temperature=0.1
    )
    answer = resp.choices[0].message.content.strip()

    if not answer:
        answer = "模型未能生成回答，请尝试换个问题或稍后重试。"

    return answer


def main():
    if len(sys.argv) < 2:
        print("Usage: python simple_rag.py \"your question here\"")
        print("Example: python simple_rag.py \"What is the test speed for frontal collisions?\"")
        sys.exit(1)

    query = " ".join(sys.argv[1:])

    if not API_KEY:
        print("ERROR: API_KEY (or OPENAI_API_KEY) not set in .env or environment.")
        sys.exit(1)

    client = OpenAI(
        api_key=API_KEY,
        base_url=BASE_URL,
    )

    print("Loading documents and creating chunks...")
    docs = load_documents()
    chunks = chunk_documents(docs)
    print(f"Total chunks created: {len(chunks)}")

    print("Stage 1: Selecting relevant chunks with LLM...")
    selected = select_relevant_chunks(query, chunks, client)
    print(f"Selected {len(selected)} chunks for answering.")

    print("Stage 2: Generating answer...")
    answer = answer_with_chunks(query, selected, client)

    print("\n" + "=" * 60)
    print("ANSWER:")
    print("=" * 60)
    print(answer)


if __name__ == "__main__":
    main()
