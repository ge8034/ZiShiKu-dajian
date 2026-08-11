"""
═══ 第4步：问答查询 ═══

功能：
  1. 加载已有索引
  2. 接收用户问题
  3. 执行混合检索 → 重排序 → 上下文组装
  4. 调用大模型生成答案（标注来源）
  5. 交互式命令行界面

运行：python step4_query.py

注意：
  - 需要在 config.py 中配置 LLM_API_KEY 和 LLM_API_BASE
  - 如果没有 API，可以用"仅检索模式"（只返回找到的资料，不生成回答）
  - 支持 OpenAI、DeepSeek、智谱、硅基流动等兼容 API
"""
import json
import os
import sys
if sys.platform == 'win32' and sys.stdout.encoding != 'utf-8':
    import io
    try: sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    except: pass
from config import (
    CHUNKS_FILE, VECTOR_DB_DIR, EMBEDDING_MODEL,
    LLM_API_KEY, LLM_API_BASE, LLM_MODEL,
    RETRIEVAL_TOP_K, FINAL_TOP_K, VECTOR_WEIGHT, KEYWORD_WEIGHT,
    EMBEDDING_USE_API, EMBEDDING_API_KEY, EMBEDDING_API_BASE, EMBEDDING_API_MODEL,
)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step3_index import hybrid_search
from sentence_transformers import SentenceTransformer
import chromadb
import numpy as np

# ═══════════════════════════════════════════════════════════
#  系统提示词（来自智能纪要：约束不编造、标注来源）
# ═══════════════════════════════════════════════════════════
SYSTEM_PROMPT = """你是星辰科技公司的内部知识助手。请严格遵循以下规则：

【信息来源规则】
1. 只能基于下方"参考资料"中的内容回答问题
2. 如果参考资料中没有相关信息，直接回答："抱歉，当前知识库中暂无相关信息，建议联系对应部门确认。"
3. 严禁编造任何信息，严禁使用你训练数据中的知识补充答案

【答案格式规则】
1. 每个答案以"根据《[文档名称]》（更新于 [日期]）："开头来引用信息
2. 如果引用了多个来源，逐一标注
3. 答案末尾列出参考文档清单

【高风险问题处理】
1. 涉及法律、财务金额、安全问题时，如果不是100%确定，必须附加"建议咨询专业部门确认"

【质量控制】
1. 回答要简洁、直接、分点列出
2. 如果参考资料之间存在矛盾，明确指出
3. 标注信息的更新时间，让用户自行判断时效性"""


def assemble_context(results: list[dict]) -> str:
    """将检索结果组装成发给大模型的上下文"""
    parts = []
    for i, r in enumerate(results):
        parts.append(
            f"[资料 {i+1}]\n"
            f"来源：《{r['doc_title']}》（{r['section_title']}）\n"
            f"更新日期：{r['update_date']}\n"
            f"所属部门：{r['department']}\n"
            f"内容：\n{r['text']}\n"
        )
    return "\n---\n".join(parts)


def ask_llm(question: str, context: str, use_api: bool = True) -> str:
    """调用大模型生成回答"""
    if not use_api:
        return None

    try:
        from openai import OpenAI
        client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_API_BASE)
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"=== 参考资料 ===\n{context}\n\n=== 用户问题 ===\n{question}\n\n请基于以上参考资料回答。"},
            ],
            temperature=0.3,
            max_tokens=1000,
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"❌ 调用大模型失败: {e}\n\n（以下是仅检索结果，你可根据检索到的资料自行判断答案）"


def main():
    print("=" * 60)
    print("  第4步：问答查询（混合检索 + 大模型生成）")
    print("=" * 60)

    # ---- 加载索引 ----
    print("加载索引...")
    # 向量索引：本地模型或 API
    embed_api = None
    if not EMBEDDING_USE_API:
        model = SentenceTransformer(EMBEDDING_MODEL)
        print(f"  本地 Embedding 模型已加载: {EMBEDDING_MODEL}")
    else:
        from openai import OpenAI
        model = None
        embed_api = OpenAI(api_key=EMBEDDING_API_KEY, base_url=EMBEDDING_API_BASE)
        print(f"  Embedding API 已就绪: {EMBEDDING_API_MODEL} @ {EMBEDDING_API_BASE}")

    client = chromadb.PersistentClient(path=VECTOR_DB_DIR)
    collection = client.get_collection("knowledge_base")

    # 关键词索引
    import joblib
    kw_path = os.path.join(os.path.dirname(CHUNKS_FILE), "keyword_index.pkl")
    kw_data = joblib.load(kw_path)
    tfidf_vec = kw_data["vectorizer"]
    tfidf_mat = kw_data["matrix"]
    chunk_texts = kw_data["texts"]

    # 全量chunks（用于结果组装）
    with open(CHUNKS_FILE, 'r', encoding='utf-8') as f:
        all_chunks = json.load(f)

    # 检查API是否配置
    use_api = LLM_API_KEY not in ("sk-your-key-here", "") and LLM_API_BASE not in ("",)
    if use_api:
        print(f"✅ 大模型已配置: {LLM_MODEL} @ {LLM_API_BASE}")
    else:
        print("⚠️  未配置大模型 API，将使用「仅检索模式」（返回找到的文档，不生成回答）")
        print("   如需启用回答生成，请编辑 config.py 设置 LLM_API_KEY 和 LLM_API_BASE")
        print("   支持的API：OpenAI、DeepSeek（deepseek-chat）、智谱（glm-4）、硅基流动等")

    print("\n输入你的问题，输入 quit 退出\n")

    # ---- 交互循环 ----
    while True:
        try:
            question = input("🔍 你的问题：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if question.lower() in ('quit', 'exit', 'q', '退出'):
            print("再见！")
            break
        if not question:
            continue

        # 1. 混合检索
        print("   ⏳ 检索中...", end=' ')
        results = hybrid_search(
            question, model, collection,
            tfidf_vec, tfidf_mat, chunk_texts, all_chunks,
            top_k=RETRIEVAL_TOP_K, embed_api_client=embed_api,
        )
        print(f"找到 {len(results)} 条相关资料")

        if not results:
            print("   ⚠️  未找到相关资料\n")
            continue

        # 2. 重排序（按分数截断）
        final_results = results[:FINAL_TOP_K]

        # 3. 显示检索结果
        print(f"   📚 最相关的 {len(final_results)} 条资料：")
        for i, r in enumerate(final_results):
            print(f"      [{i+1}] {r['doc_title']} > {r['section_title']} (分数:{r['score']}, {r['update_date']})")

        # 4. 组装上下文
        context = assemble_context(final_results)

        # 5. 调用大模型
        if use_api:
            print("   ⏳ 生成回答中...")
            answer = ask_llm(question, context, use_api=True)
            print(f"\n📝 回答：\n{answer}\n")
        else:
            # 仅检索模式：直接展示检索到的原文
            print(f"\n📝 检索结果（仅检索模式）：")
            for i, r in enumerate(final_results):
                print(f"\n--- [{i+1}] {r['doc_title']} · {r['section_title']} · {r['update_date']} ---")
                print(r['text'][:300])
                if len(r['text']) > 300:
                    print("...(截断，原文更长)")
            print()

if __name__ == "__main__":
    main()
