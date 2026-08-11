"""
═══ 第5步：评测验证 ═══

功能：
  1. 加载 questions.json 中的评测问题集（20条真实问题）
  2. 每条问题执行混合检索
  3. 验证 Top-3 搜索结果是否命中预期的文档
  4. 输出量化指标：命中率（Hit Rate）、平均倒数排名（MRR）

运行：python step5_eval.py
"""
import json
import os
import sys
if sys.platform == 'win32' and sys.stdout.encoding != 'utf-8':
    import io
    try: sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    except: pass
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    CHUNKS_FILE, VECTOR_DB_DIR, EMBEDDING_MODEL, RETRIEVAL_TOP_K,
    EMBEDDING_USE_API, EMBEDDING_API_KEY, EMBEDDING_API_BASE, EMBEDDING_API_MODEL,
)
from step3_index import hybrid_search
import chromadb

def evaluate():
    print("=" * 60)
    print("  第5步：评测验证")
    print("=" * 60)

    # 加载索引
    print("加载索引...")
    embed_api = None
    if not EMBEDDING_USE_API:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(EMBEDDING_MODEL)
    else:
        from openai import OpenAI
        model = None
        embed_api = OpenAI(api_key=EMBEDDING_API_KEY, base_url=EMBEDDING_API_BASE)
        print(f"  Embedding API: {EMBEDDING_API_MODEL}")

    chroma_client = chromadb.PersistentClient(path=VECTOR_DB_DIR)
    collection = chroma_client.get_collection("knowledge_base")

    import joblib
    kw_path = os.path.join(os.path.dirname(CHUNKS_FILE), "keyword_index.pkl")
    kw_data = joblib.load(kw_path)

    with open(CHUNKS_FILE, 'r', encoding='utf-8') as f:
        all_chunks = json.load(f)

    # 加载评测问题
    with open(os.path.join(os.path.dirname(CHUNKS_FILE), "..", "questions.json"), 'r', encoding='utf-8') as f:
        questions = json.load(f)

    print(f"评测问题数: {len(questions)}\n")

    # 评测指标
    hits = 0           # Top-3 命中预期文档的次数
    hit_at_1 = 0       # Top-1 命中的次数
    reciprocal_ranks = []  # 倒数排名
    details = []

    for q in questions:
        results = hybrid_search(
            q["question"], model, collection,
            kw_data["vectorizer"], kw_data["matrix"], kw_data["texts"],
            all_chunks, top_k=RETRIEVAL_TOP_K, embed_api_client=embed_api,
        )
        top3 = results[:3]

        # 检查是否命中
        hit = any(q["expected_doc"] == r["source_file"] for r in top3)
        hit1 = top3 and q["expected_doc"] == top3[0]["source_file"]

        # 计算倒数排名（MRR）
        rr = 0
        for rank, r in enumerate(top3, start=1):
            if q["expected_doc"] == r["source_file"]:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

        if hit:
            hits += 1
        if hit1:
            hit_at_1 += 1

        # 记录详情
        top_sources = [r["source_file"][:20] for r in top3]
        detail = {
            "id": q["id"],
            "question": q["question"],
            "expected": q["expected_doc"],
            "top3_sources": [r["source_file"] for r in top3],
            "top3_scores": [round(r["score"], 4) for r in top3],
            "hit": hit,
            "hit_at_1": hit1,
            "reciprocal_rank": round(rr, 4),
        }
        details.append(detail)

        # 实时输出
        status = "✅" if hit else "❌"
        print(f"  {status} Q{q['id']:02d}: {q['question']}")
        print(f"      预期: {q['expected_doc']} → 实际Top3: {top_sources}  (RR={rr:.2f})")

    # 汇总指标
    hit_rate = hits / len(questions) * 100
    hit1_rate = hit_at_1 / len(questions) * 100
    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)

    print("\n" + "=" * 60)
    print("  评测结果汇总")
    print("=" * 60)
    print(f"  Hit Rate (Top-3命中率):  {hit_rate:.1f}%  ({hits}/{len(questions)})")
    print(f"  Hit@1 (首位命中率):      {hit1_rate:.1f}%  ({hit_at_1}/{len(questions)})")
    print(f"  MRR (平均倒数排名):      {mrr:.4f}")

    # 保存详细结果
    report = {
        "summary": {
            "total": len(questions),
            "hit_rate": round(hit_rate, 1),
            "hit_at_1": round(hit1_rate, 1),
            "mrr": round(mrr, 4),
        },
        "details": details,
    }
    report_path = os.path.join(os.path.dirname(CHUNKS_FILE), "eval_report.json")
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n  详细报告已保存到: {report_path}")

    # 找出失败的问题
    failed = [d for d in details if not d["hit"]]
    if failed:
        print(f"\n  ⚠️  未命中的 {len(failed)} 个问题（需要优化索引/切块策略）：")
        for d in failed:
            print(f"     Q{d['id']:02d}: {d['question']}")
            print(f"          预期: {d['expected']}")
            print(f"          实际: {d['top3_sources']}")

if __name__ == "__main__":
    evaluate()
