"""
═══ 第1步：数据准备与清洗 ═══

功能：
  1. 加载 data/ 目录下的所有 Markdown 文档
  2. 解析元数据（版本号、更新日期、制定部门）
  3. 清洗文本（去除多余空白、统一格式）
  4. 保存清洗后的结构化文档到 output/cleaned_docs.json

运行：python step1_prepare.py
"""
import json
import re
import os
import sys
# 解决 Windows 终端 GBK 编码问题
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from config import DATA_DIR, CLEANED_DIR

def parse_metadata(content: str, filename: str) -> dict:
    """从 Markdown 内容中提取元数据"""
    meta = {
        "source_file": filename,
        "title": filename.replace(".md", ""),
        "version": "",
        "update_date": "",
        "department": "",
        "scope": "全体员工",
    }
    # 解析引用块中的元数据：> 版本：xxx | 更新日期：xxx | 制定部门：xxx
    quote_match = re.search(r'>\s*版本[：:]\s*([^\n|]+)', content)
    if quote_match:
        meta["version"] = quote_match.group(1).strip()
    date_match = re.search(r'更新日期[：:]\s*([^\n|]+)', content)
    if date_match:
        meta["update_date"] = date_match.group(1).strip()
    dept_match = re.search(r'制定部门[：:]\s*([^\n|]+)', content)
    if dept_match:
        meta["department"] = dept_match.group(1).strip()
    scope_match = re.search(r'适用范围[：:]\s*([^\n|]+)', content)
    if scope_match:
        meta["scope"] = scope_match.group(1).strip()
    return meta

def clean_text(content: str) -> str:
    """清洗文档内容"""
    # 去掉元数据行（> 版本... 那行）
    content = re.sub(r'>\s*版本[：:].*\n', '', content)
    # 统一中文标点两侧的无意义空格
    content = re.sub(r'\s{3,}', '\n\n', content)  # 3个以上连续空格→换段
    # 去除行尾空格
    content = '\n'.join(line.rstrip() for line in content.split('\n'))
    # 去除连续3个以上的空行
    content = re.sub(r'\n{4,}', '\n\n\n', content)
    # 去除首尾空白
    content = content.strip()
    return content

def main():
    print("=" * 60)
    print("  第1步：数据准备与清洗")
    print("=" * 60)

    md_files = [f for f in os.listdir(DATA_DIR) if f.endswith('.md')]
    print(f"\n发现 {len(md_files)} 份文档：")
    for f in md_files:
        print(f"  - {f}")

    cleaned_docs = []
    for fname in md_files:
        fpath = os.path.join(DATA_DIR, fname)
        with open(fpath, 'r', encoding='utf-8') as f:
            raw = f.read()

        meta = parse_metadata(raw, fname)
        clean = clean_text(raw)

        doc = {"metadata": meta, "content": clean}
        cleaned_docs.append(doc)

        print(f"\n✓ {fname}")
        print(f"    版本: {meta['version']} | 日期: {meta['update_date']} | 部门: {meta['department']}")
        print(f"    原始长度: {len(raw)} 字符 → 清洗后: {len(clean)} 字符")

    # 保存
    output_path = os.path.join(CLEANED_DIR, "cleaned_docs.json")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(cleaned_docs, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 清洗完成！结果已保存到 {output_path}")
    print(f"   共处理 {len(cleaned_docs)} 份文档")

if __name__ == "__main__":
    main()
