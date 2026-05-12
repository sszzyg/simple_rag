import os
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from simple_rag import (
    load_documents,
    chunk_documents,
    select_relevant_chunks,
    answer_with_chunks,
    PROVIDER,
    BASE_URL,
    MODEL,
    API_KEY,
    call_with_retry,
)

st.set_page_config(page_title="Simple RAG 知识库", page_icon="📚", layout="centered")

load_dotenv()

st.title("📚 Simple RAG 知识库")
st.caption("基于 6 份 Euro NCAP / CA 汽车安全测试协议 · 纯 LLM 检索（无向量库）")

# Sidebar info
with st.sidebar:
    st.header("系统信息")
    st.write("• 文档来源：6 份 Markdown 协议文件")
    st.write("• 检索方式：LLM 自主挑选相关片段")
    st.write(f"• 提供商：{PROVIDER.upper()}")
    st.write(f"• 模型：{MODEL}")
    st.write("• Chunk 大小：1500 字符（重叠 200）")
    if st.button("重新加载文档"):
        st.cache_data.clear()
        st.rerun()

# Question input
query = st.text_input(
    "请输入您的问题（支持中文/英文）：",
    placeholder="例如：低环境光条件下的测试要求是什么？",
    key="query_input"
)

if st.button("提交问题", type="primary", disabled=not query.strip()):
    if not API_KEY:
        st.error("❌ 未找到 API_KEY，请在 .env 文件中设置（支持 Kimi / OpenAI）")
        st.stop()

    client = OpenAI(
        api_key=API_KEY,
        base_url=BASE_URL,
    )

    # Progress
    progress = st.progress(0, text="正在加载并切片文档...")
    docs = load_documents()
    chunks = chunk_documents(docs)
    progress.progress(30, text=f"已创建 {len(chunks)} 个文档片段")

    progress.progress(50, text="LLM 正在检索相关片段...")
    selected = select_relevant_chunks(query, chunks, client)
    progress.progress(70, text=f"已选中 {len(selected)} 个最相关片段")

    progress.progress(85, text="正在生成回答...")
    answer = answer_with_chunks(query, selected, client)
    progress.progress(100, text="完成！")

    st.success("回答已生成")

    # Answer - always show first and clearly
    st.markdown("### 📝 最终回答")
    if answer and len(answer) > 20:
        st.markdown(answer)
    else:
        st.warning("模型未返回有效回答内容，以下是检索到的原始片段：")

    # Sources - shown after the answer
    if selected:
        st.markdown("### 📖 参考片段（已按相关性排序）")
        for c in selected:
            with st.expander(f"Chunk {c['id']} · {c['source']}", expanded=False):
                st.text(c['content'][:800] + ("..." if len(c['content']) > 800 else ""))
                st.caption(f"来源文件：{c['source']}")

    # Reset button
    if st.button("问下一个问题"):
        st.rerun()
else:
    st.info("👆 在上方输入问题后点击「提交问题」即可开始检索与回答")

st.divider()
st.caption("提示：首次运行会较慢，因为需要下载模型参数。后续查询速度很快。")