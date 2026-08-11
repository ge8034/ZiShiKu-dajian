"""
═══ 第2步：语义切块 ═══

功能：
  1. 加载清洗后的文档
  2. 按标题层级（H1/H2/H3）作为自然切分边界
  3. 超长段落按 CHUNK_SIZE 二次切分，相邻块保留 CHUNK_OVERLAP 重叠
  4. 每个块携带：文档标题、章节标题、更新日期、部门
  5. 保存到 output/chunks.json

运行：python step2_chunk.py
"""
import json
import re
import os
import sys
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from config import CLEANED_DIR, CHUNKS_FILE, CHUNK_SIZE, CHUNK_OVERLAP

def split_by_headers(content: str) -> list[dict]:
    """
    按 Markdown 标题（## 和 ###）将文档拆成段落组。
    每个段落组包含 {section_title, text}。
    """
    # 用 ## 作为一级切分边界
    sections = []
    # 匹配 ## 标题行
    parts = re.split(r'\n(?=## )', content)
    for part in parts:
        part = part.strip()
        if not part:
            continue
        # 提取标题
        title_match = re.match(r'##\s+(.+)', part)
        section_title = title_match.group(1).strip() if title_match else "概述"
        sections.append({"section_title": section_title, "text": part})
    return sections

def chunk_text(text: str, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP) -> list[str]:
    """
    将长文本按语义边界切成小块。
    优先在句号、换行等自然边界处切断。
    """
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end >= len(text):
            chunks.append(text[start:].strip())
            break

        # 在 chunk_size 附近找最佳切断点
        # 优先级：段落换行 > 句号 > 分号 > 逗号
        search_start = max(start, end - 200)
        chunk_slice = text[search_start:end + 50]

        best_cut = end
        for sep in ['\n\n', '\n', '。', '；', '，', ' ']:
            # 在 chunk_size 位置附近找分隔符
            idx = text.rfind(sep, start, end + 50)
            if idx > start + chunk_size // 2:  # 不要太短
                best_cut = idx + len(sep)
                break

        chunks.append(text[start:best_cut].strip())
        start = best_cut - overlap
        if start <= 0:
            start = 0

    # 过滤太短的尾巴
    chunks = [c for c in chunks if len(c) > 20]
    return chunks

def main():
    print("=" * 60)
    print("  第2步：语义切块")
    print("=" * 60)
    print(f"  块大小: {CHUNK_SIZE} 字符 | 重叠: {CHUNK_OVERLAP} 字符")

    # 加载清洗后的文档
    with open(os.path.join(CLEANED_DIR, "cleaned_docs.json"), 'r', encoding='utf-8') as f:
        docs = json.load(f)

    all_chunks = []
    chunk_id = 0

    for doc in docs:
        meta = doc["metadata"]
        content = doc["content"]
        sections = split_by_headers(content)

        print(f"\n📄 {meta['source_file']} → 切分为 {len(sections)} 个章节")

        for sec in sections:
            sub_chunks = chunk_text(sec["text"])
            for i, c in enumerate(sub_chunks):
                all_chunks.append({
                    "chunk_id": chunk_id,
                    "source_file": meta["source_file"],
                    "doc_title": meta["title"],
                    "section_title": sec["section_title"],
                    "version": meta["version"],
                    "update_date": meta["update_date"],
                    "department": meta["department"],
                    "text": c,
                    "char_count": len(c),
                })
                chunk_id += 1
            if sub_chunks:
                print(f"  └─ {sec['section_title']}: {len(sub_chunks)} 个块")

    # 保存
    with open(CHUNKS_FILE, 'w', encoding='utf-8') as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    # 统计
    lengths = [c["char_count"] for c in all_chunks]
    print(f"\n✅ 切块完成！结果已保存到 {CHUNKS_FILE}")
    print(f"   总块数: {len(all_chunks)}")
    print(f"   平均块长: {sum(lengths)//len(lengths)} 字符")
    print(f"   最短/最长: {min(lengths)} / {max(lengths)} 字符")

    # 打印前3个块的预览
    print(f"\n📋 前3个块预览：")
    for c in all_chunks[:3]:
        print(f"   [{c['chunk_id']}] {c['doc_title']} > {c['section_title']}")
        print(f"        ({c['char_count']}字) {c['text'][:80]}...")

if __name__ == "__main__":
    main()
