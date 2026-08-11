"""
全局配置文件 —— 修改这里的参数来适配你的环境
"""
import os

# ============================================================
# 1. 路径配置
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")                # 原始文档目录
CLEANED_DIR = os.path.join(BASE_DIR, "output")           # 清洗后输出
CHUNKS_FILE = os.path.join(CLEANED_DIR, "chunks.json")   # 切块结果
VECTOR_DB_DIR = os.path.join(BASE_DIR, "vector_db")      # 向量库持久化目录

os.makedirs(CLEANED_DIR, exist_ok=True)

# ============================================================
# 2. 文档切块配置
# ============================================================
CHUNK_SIZE = 800      # 每个块的目标字符数（中文约400-800字）
CHUNK_OVERLAP = 150   # 相邻块之间的重叠字符数

# ============================================================
# 3. Embedding 模型配置
# ============================================================
# 国内用户推荐设置环境变量：
#   set HF_ENDPOINT=https://hf-mirror.com
# 然后再运行（mirror 的速度比直连快很多）

# 方案A（免费本地，推荐）：BGE 中文小模型，通过 HF mirror 下载约100MB
EMBEDDING_MODEL = "API"

# 方案B（免费本地，备选）：如果 BGE 下载不了，改用这个更小的模型
# EMBEDDING_MODEL = "shibing624/text2vec-base-chinese"

# 方案C（API，需付费）：如果你有 SiliconFlow/OpenAI 等 API
# 把 EMBEDDING_MODEL 设为 "api"，然后填入以下信息：
EMBEDDING_USE_API =  True  # 设为 True 启用 API Embedding
EMBEDDING_API_KEY = "sk-89ff652c3b0a4103a450735658ef04e0.Osey0z4nTbwmTtwQ"#("EMBEDDING_API_KEY", "sk-your-key")
EMBEDDING_API_BASE = "https://open.bigmodel.cn/api/paas/v4"  # GLM
EMBEDDING_API_MODEL = "embedding-2"        # GLM上的 BGE 模型

# ============================================================
# 4. 大模型 API 配置（用于最终生成回答，可选）
# ============================================================
LLM_API_KEY = os.getenv("OPENAI_API_KEY", "sk-89ff652c3b0a4103a450735658ef04e0.Osey0z4nTbwmTtwQ")
LLM_API_BASE = os.getenv("OPENAI_API_BASE", "https://open.bigmodel.cn/api/paas/v4")
LLM_MODEL = os.getenv("LLM_MODEL", "glm-4-flash")

# ============================================================
# 5. 检索配置
# ============================================================
RETRIEVAL_TOP_K = 10       # 初检索取前几条
FINAL_TOP_K = 5            # 重排序后保留几条发给大模型
VECTOR_WEIGHT = 0.7        # 向量搜索结果权重
KEYWORD_WEIGHT = 0.3       # 关键词搜索结果权重
