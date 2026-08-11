"""
═══ 第3步：建立索引（向量索引 + 关键词索引 + 元数据索引） ═══

功能：
  1. 向量索引：用 BGE 中文模型/API 将每个块转为向量，存入 ChromaDB
  2. 关键词索引：用 jieba 分词 + TF-IDF 建立精确关键词匹配
  3. 元数据索引：按部门/日期/文档类型等维度建立过滤索引

运行前（国内用户必做）：
  set HF_ENDPOINT=https://hf-mirror.com
  python step3_index.py

如果想用 API Embedding 代替本地模型：
  编辑 config.py：EMBEDDING_USE_API = True，并填入 API_KEY
"""
import json
import os
import sys
if sys.platform == 'win32' and sys.stdout.encoding != 'utf-8':
    import io
    try: sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    except: pass
import pickle
import numpy as np
from config import (
    CHUNKS_FILE, VECTOR_DB_DIR, EMBEDDING_MODEL, RETRIEVAL_TOP_K,
    VECTOR_WEIGHT, KEYWORD_WEIGHT,
    EMBEDDING_USE_API, EMBEDDING_API_KEY, EMBEDDING_API_BASE, EMBEDDING_API_MODEL,
)


def build_vector_index(chunks: list[dict]):
    import chromadb

    texts = [c["text"] for c in chunks]

    if EMBEDDING_USE_API:
        # 方案B：用 API 生成 Embedding
        return build_vector_index_api(chunks, texts)
    else:
        # 方案A：本地模型
        return build_vector_index_local(chunks, texts)


def build_vector_index_local(chunks, texts):
    """本地模型：BGE / text2vec"""
    from sentence_transformers import SentenceTransformer
    import chromadb

    print("\n--- 向量索引（本地模型）---")
    print(f"   模型: {EMBEDDING_MODEL}")
    print("   正在加载模型（首次运行会自动下载，约100MB，请耐心等待）...")

    # 检查 HF_ENDPOINT
    hf_endpoint = os.environ.get("HF_ENDPOINT", "")
    if hf_endpoint:
        print(f"   HF 镜像: {hf_endpoint}")
    else:
        print("   ⚠️  未设置 HF_ENDPOINT，国内用户请先执行：set HF_ENDPOINT=https://hf-mirror.com")

    model = SentenceTransformer(EMBEDDING_MODEL)

    print(f"   正在向量化 {len(texts)} 个文本块...")
    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)

    return store_to_chromadb(chunks, texts, embeddings)


def build_vector_index_api(chunks, texts):
    """API Embedding：SiliconFlow / OpenAI 等"""
    from openai import OpenAI
    import chromadb

    print("\n--- 向量索引（API）---")
    print(f"   API: {EMBEDDING_API_BASE}")
    print(f"   模型: {EMBEDDING_API_MODEL}")

    client = OpenAI(api_key=EMBEDDING_API_KEY, base_url=EMBEDDING_API_BASE)
    embeddings = []

    batch_size = 16
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        resp = client.embeddings.create(model=EMBEDDING_API_MODEL, input=batch)
        for item in resp.data:
            embeddings.append(item.embedding)
        print(f"   {min(i+batch_size, len(texts))}/{len(texts)} 条已完成")

    embeddings = np.array(embeddings)
    # 归一化
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.maximum(norms, 1e-12)

    return store_to_chromadb(chunks, texts, embeddings)


def store_to_chromadb(chunks, texts, embeddings):
    """存入 ChromaDB"""
    import chromadb

    print("   存入 ChromaDB...")
    client = chromadb.PersistentClient(path=VECTOR_DB_DIR)
    try:
        client.delete_collection("knowledge_base")
    except Exception:
        pass
    collection = client.create_collection(
        name="knowledge_base",
        metadata={"hnsw:space": "cosine"},
    )

    batch_size = 500
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]
        collection.add(
            ids=[str(c["chunk_id"]) for c in batch],
            embeddings=embeddings[i:i+batch_size].tolist(),
            metadatas=[{
                "source_file": c["source_file"],
                "doc_title": c["doc_title"],
                "section_title": c["section_title"],
                "update_date": c["update_date"],
                "department": c["department"],
            } for c in batch],
            documents=[c["text"] for c in batch],
        )
        print(f"     已写入 {min(i+batch_size, len(chunks))}/{len(chunks)} 条")

    print(f"   ✓ 向量索引完成，{len(chunks)} 条记录")
    return collection


# ═══════════════════════════════════════════════════════════
#  关键词索引
# ═══════════════════════════════════════════════════════════
def build_keyword_index(chunks: list[dict]):
    """用 jieba + TF-IDF 建立关键词索引"""
    print("\n--- 关键词索引 ---")
    print("   使用 jieba 分词 + TF-IDF")

    import jieba
    from sklearn.feature_extraction.text import TfidfVectorizer

    # 预分词：先对所有文本做 jieba 分词，避免 pickle 闭包问题
    texts = [c["text"] for c in chunks]
    texts_cut = [' '.join(jieba.cut(t)) for t in texts]

    print(f"   正在构建 TF-IDF 矩阵（{len(texts)} 条）...")
    # 用 identity tokenizer，因为我们已经分好词了
    vectorizer = TfidfVectorizer(
        tokenizer=str.split,
        max_features=5000,
        ngram_range=(1, 2),
    )
    tfidf_matrix = vectorizer.fit_transform(texts_cut)
    print(f"   ✓ 关键词索引完成，词汇量: {len(vectorizer.get_feature_names_out())}")

    return vectorizer, tfidf_matrix, texts_cut


# ═══════════════════════════════════════════════════════════
#  元数据索引
# ═══════════════════════════════════════════════════════════
def build_metadata_index(chunks: list[dict]):
    """建立元数据索引"""
    print("\n--- 元数据索引 ---")
    by_department = {}
    by_date = sorted(chunks, key=lambda c: c["update_date"], reverse=True)
    by_doc = {}

    for c in chunks:
        dept = c.get("department", "未知")
        doc = c.get("source_file", "未知")
        by_department.setdefault(dept, []).append(c["chunk_id"])
        by_doc.setdefault(doc, []).append(c["chunk_id"])

    meta_index = {
        "by_department": by_department,
        "sorted_by_date": [c["chunk_id"] for c in by_date],
        "by_doc": by_doc,
        "departments": list(by_department.keys()),
        "documents": list(by_doc.keys()),
    }
    with open(os.path.join(os.path.dirname(CHUNKS_FILE), "meta_index.json"), 'w', encoding='utf-8') as f:
        json.dump(meta_index, f, ensure_ascii=False, indent=2)

    print(f"   部门: {meta_index['departments']}")
    print(f"   文档: {meta_index['documents']}")
    print(f"   ✓ 元数据索引完成")
    return meta_index


# ═══════════════════════════════════════════════════════════
#  混合检索（可供 step4/step5 导入）
# ═══════════════════════════════════════════════════════════
def hybrid_search(query: str, model, chroma_collection,
                  tfidf_vectorizer, tfidf_matrix, chunk_texts,
                  all_chunks: list[dict],
                  top_k=RETRIEVAL_TOP_K,
                  embed_api_client=None):
    """
    混合检索：向量搜索 + 关键词搜索，加权融合后返回 Top-K。
    model: SentenceTransformer 实例（本地模式）或 None（API模式）
    embed_api_client: OpenAI 客户端实例（API模式下的查询编码用）
    """
    import jieba
    from sklearn.metrics.pairwise import cosine_similarity

    # 1. 向量搜索
    if model is not None:
        q_embedding = model.encode([query], normalize_embeddings=True)[0].tolist()
    elif embed_api_client is not None:
        resp = embed_api_client.embeddings.create(
            model=EMBEDDING_API_MODEL, input=[query]
        )
        q_embedding = resp.data[0].embedding
    else:
        q_embedding = None

    if q_embedding is not None:
        vec_results = chroma_collection.query(
            query_embeddings=[q_embedding],
            n_results=top_k,
        )
        vec_scores = {}
        for i, cid in enumerate(vec_results["ids"][0]):
            distance = vec_results["distances"][0][i] if vec_results.get("distances") else 0
            vec_scores[cid] = 1 - distance
    else:
        vec_scores = {}

    # 2. 关键词搜索
    q_cut = ' '.join(jieba.cut(query))
    q_vec = tfidf_vectorizer.transform([q_cut])
    kw_sim = cosine_similarity(q_vec, tfidf_matrix)[0]
    kw_top_indices = np.argsort(kw_sim)[-top_k:][::-1]
    kw_scores = {str(i): float(kw_sim[i]) for i in kw_top_indices if kw_sim[i] > 0}

    # 3. 融合
    fused = {}
    for cid, score in vec_scores.items():
        fused[cid] = fused.get(cid, 0) + VECTOR_WEIGHT * score
    for cid, score in kw_scores.items():
        fused[cid] = fused.get(cid, 0) + KEYWORD_WEIGHT * score

    sorted_ids = sorted(fused.keys(), key=lambda x: fused[x], reverse=True)[:top_k]

    chunk_map = {str(c["chunk_id"]): c for c in all_chunks}
    results = []
    for cid in sorted_ids:
        if cid in chunk_map:
            c = chunk_map[cid].copy()
            c["score"] = round(fused[cid], 4)
            c["score_breakdown"] = {
                "vector": round(vec_scores.get(cid, 0), 4),
                "keyword": round(kw_scores.get(cid, 0), 4),
            }
            results.append(c)
    return results


# ═══════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════
def main():
    print("=" * 60)
    print("  第3步：建立三种索引")
    print("=" * 60)

    with open(CHUNKS_FILE, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    print(f"加载 {len(chunks)} 个文本块")

    # 1. 向量索引
    collection = build_vector_index(chunks)

    # 2. 关键词索引
    tfidf_vec, tfidf_mat, chunk_texts = build_keyword_index(chunks)

    # 3. 元数据索引
    meta_index = build_metadata_index(chunks)

    # 保存关键词索引数据（用 joblib，支持 lambda tokenizer）
    import joblib
    kw_data = {"vectorizer": tfidf_vec, "matrix": tfidf_mat, "texts": chunk_texts}
    joblib.dump(kw_data, os.path.join(os.path.dirname(CHUNKS_FILE), "keyword_index.pkl"))

    # ---- 试跑一条查询 ----
    print("\n" + "=" * 60)
    print("  试跑：混合检索测试")
    print("=" * 60)
    test_query = "加班费怎么算？"
    print(f"查询：「{test_query}」\n")

    # 加载模型/客户端用于查询
    embed_api = None
    if not EMBEDDING_USE_API:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(EMBEDDING_MODEL)
        print("  本地模型已加载，开始检索...")
    else:
        from openai import OpenAI
        model = None
        embed_api = OpenAI(api_key=EMBEDDING_API_KEY, base_url=EMBEDDING_API_BASE)
        print("  Embedding API 已就绪，开始检索...")

    results = hybrid_search(
        test_query, model, collection,
        tfidf_vec, tfidf_mat, chunk_texts, chunks,
        embed_api_client=embed_api,
    )

    for i, r in enumerate(results):
        print(f"  [{i+1}] 分数: {r['score']} (向量:{r['score_breakdown']['vector']} 关键词:{r['score_breakdown']['keyword']})")
        print(f"      来源: {r['doc_title']} > {r['section_title']} ({r['update_date']})")
        print(f"      内容: {r['text'][:100]}...\n")

    print(f"✅ 索引搭建完成！")
    print(f"   向量库路径: {VECTOR_DB_DIR}")
    print(f"   可运行 step4_query.py 开始交互式问答")


if __name__ == "__main__":
    main()
