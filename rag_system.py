# rag_system.py —— 电力规程RAG系统（命令行版）
import requests
import json
import os
import math
import re
from typing import List, Tuple    # ← 加这一行！
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("DASHSCOPE_API_KEY")
if not API_KEY:
    raise ValueError("❌ 请设置环境变量 DASHSCOPE_API_KEY 或在.env文件中配置")

EMBEDDING_URL = "https://dashscope.aliyuncs.com/api/v1/services/embeddings/text-embedding/text-embedding"
LLM_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"


class RAGSystem:
    def __init__(self):
        self.chunks = []           # List[dict]: {"id": "第1条", "content": "...", "source": "..."}
        self.embeddings = []       # List[List[float]]
        self.bm25 = None
        self.tokenized_chunks = []
        print("✅ RAG系统初始化完成")

    def load_docs(self, file_path: str) -> str:
        print(f"📄 正在读取文档: {file_path}")
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            print(f"✅ 读取成功，共 {len(content)} 个字符")
            return content
        except FileNotFoundError:
            print(f"❌ 文件不存在: {file_path}")
            return ""
        except Exception as e:
            print(f"❌ 读取错误: {e}")
            return ""

    def _extract_source(self, text: str) -> str:
        """从文本末尾提取（来源：...）"""
        match = re.search(r'（来源：([^）]+)）', text)
        if match:
            return match.group(1).strip()
        return ""

    def split_documents(self, text: str) -> List[dict]:
        print(f"✂️ 正在按'第X条'语义切分文档...")
        pattern = r'(第\d+条\s+)'
        parts = re.split(pattern, text)

        chunks = []
        current_content = ""
        current_id = None

        for part in parts:
            if not part.strip():
                continue
            match = re.match(r'(第\d+条)\s+', part)
            if match:
                # 保存上一个
                if current_id and current_content.strip():
                    full_text = f"{current_id} {current_content.strip()}"
                    chunks.append({
                        "id": current_id,
                        "content": full_text,
                        "source": self._extract_source(full_text)
                    })
                # 开始新的
                current_id = match.group(1)
                current_content = part[len(match.group(0)):]
            else:
                current_content += part

        # 最后一个
        if current_id and current_content.strip():
            full_text = f"{current_id} {current_content.strip()}"
            chunks.append({
                "id": current_id,
                "content": full_text,
                "source": self._extract_source(full_text)
            })

        self.chunks = [c for c in chunks if len(c["content"]) > 30]
        print(f"✅ 切分完成，共 {len(self.chunks)} 个chunk")
        for i, chunk in enumerate(self.chunks):
            display = chunk['content'][:120] + "..." if len(chunk['content']) > 120 else chunk['content']
            print(f"\n--- Chunk {i + 1} [{chunk['id']}] (长度{len(chunk['content'])}) ---")
            print(display)
        return self.chunks

    def get_embedding(self, text: str) -> List[float]:
        headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        }
        data = {
            "model": "text-embedding-v1",
            "input": {"texts": [text]}
        }
        try:
            response = requests.post(EMBEDDING_URL, headers=headers, json=data, timeout=30)
            result = response.json()
            if response.status_code == 200:
                embedding = result["output"]["embeddings"][0]["embedding"]
                return embedding
            else:
                print(f"❌ Embedding API错误: {result}")
                return []
        except Exception as e:
            print(f"❌ Embedding请求失败: {e}")
            return []

    def add_to_vectorstore(self):
        print(f"\n🔢 正在为 {len(self.chunks)} 个chunk生成向量...")
        self.embeddings = []
        for i, chunk in enumerate(self.chunks):
            print(f"  处理第 {i + 1}/{len(self.chunks)} 个chunk [{chunk['id']}]...", end="\r")
            embedding = self.get_embedding(chunk["content"])
            if embedding:
                self.embeddings.append(embedding)
            else:
                print(f"\n❌ {chunk['id']} 向量化失败，跳过")
        print(f"\n✅ 向量存储完成，共 {len(self.embeddings)} 个向量")

    def cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        magnitude1 = math.sqrt(sum(a * a for a in vec1))
        magnitude2 = math.sqrt(sum(b * b for b in vec2))
        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0
        return dot_product / (magnitude1 * magnitude2)

    def rewrite_query(self, query: str) -> str:
        # 三比值法在第50条且较概括，扩展查询提升召回
        if "三比值法" in query and len(query) < 20:
            return "变压器油色谱分析三比值法编码规则"
        # 绝缘电阻测量，引导到GB50150相关条款
        if "绝缘电阻" in query and "兆欧表" not in query and "测量" not in query:
            return f"测量绝缘电阻标准及兆欧表要求 {query}"
        return query

    def retrieve(self, query: str, k: int = 3) -> List[Tuple[int, dict, float]]:
        """返回: [(chunk_index, chunk_dict, cosine_score), ...]"""
        print(f"\n🔍 检索问题: '{query}'")
        rewritten_query = self.rewrite_query(query)
        if rewritten_query != query:
            print(f"📝 问题改写: '{query}' → '{rewritten_query}'")
            query = rewritten_query

        query_embedding = self.get_embedding(query)
        if not query_embedding:
            print("❌ 问题向量化失败")
            return []

        similarities = []
        for i, chunk_embedding in enumerate(self.embeddings):
            score = self.cosine_similarity(query_embedding, chunk_embedding)
            similarities.append((i, self.chunks[i], score))
        similarities.sort(key=lambda x: x[2], reverse=True)
        top_k = similarities[:k]

        print(f"✅ 找到最相关的 {k} 个chunk:")
        for i, (idx, chunk, score) in enumerate(top_k):
            print(f"  [{i + 1}] {chunk['id']} | 相似度: {score:.4f}")
            print(f"      内容: {chunk['content'][:80]}...")
        return top_k

    def init_bm25(self):
        print(f"\n📚 正在初始化BM25检索...")
        self.tokenized_chunks = []
        for chunk in self.chunks:
            tokens = list(chunk["content"])
            self.tokenized_chunks.append(tokens)
        from rank_bm25 import BM25Okapi
        self.bm25 = BM25Okapi(self.tokenized_chunks)
        print(f"✅ BM25初始化完成，共 {len(self.tokenized_chunks)} 个文档")

    def bm25_search(self, query: str, k: int = 3) -> List[Tuple[int, float]]:
        query_tokens = list(query)
        scores = self.bm25.get_scores(query_tokens)
        indexed_scores = [(i, scores[i]) for i in range(len(scores))]
        indexed_scores.sort(key=lambda x: x[1], reverse=True)
        return indexed_scores[:k]

    def hybrid_search(self, query: str, k: int = 3) -> List[Tuple[dict, float]]:
        print(f"\n🔍 混合检索: '{query}'")
        vector_results = self.retrieve(query, k=20)   # [(idx, dict, score), ...]
        bm25_results = self.bm25_search(query, k=20)  # [(idx, score), ...]

        k_rrf = 60
        rrf_scores = {}

        for rank, (idx, _, _) in enumerate(vector_results):
            rrf_scores[idx] = rrf_scores.get(idx, 0) + 1.0 / (k_rrf + rank + 1)
        for rank, (idx, _) in enumerate(bm25_results):
            rrf_scores[idx] = rrf_scores.get(idx, 0) + 1.0 / (k_rrf + rank + 1)

        sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        final_results = []
        for idx, score in sorted_results[:k]:
            final_results.append((self.chunks[idx], score))

        print(f"✅ 混合检索完成，Top-{k}结果:")
        for i, (chunk, score) in enumerate(final_results):
            print(f"  [{i + 1}] {chunk['id']} | RRF分数: {score:.4f}")
            print(f"      内容: {chunk['content'][:80]}...")
        return final_results

    def _ensure_source(self, answer: str, chunks: List[Tuple[dict, float]]) -> str:
        """保险：如果LLM没标来源，自动追加"""
        if "[依据：" in answer:
            return answer
        sources = []
        for chunk, _ in chunks:
            src = chunk.get("source", "")
            if src and src not in sources:
                sources.append(src)
        if sources:
            source_str = "；".join(sources[:3])
            answer = answer.strip() + f"\n\n[依据：{source_str}]"
        return answer

    def generate(self, query: str, retrieved_chunks: List[Tuple[dict, float]]) -> str:
        if not retrieved_chunks:
            return "未找到相关信息"

        context = "\n\n".join([
            f"[内部编号：{chunk['id']}]\n{chunk['content']}"
            for chunk, _ in retrieved_chunks
        ])

        system_prompt = """你是一名电力行业规程专家，严格根据用户提供的参考资料回答问题。
参考资料中每条都已标注真实来源，如（来源：DL 408-1991，第5条）。

规则：
1. 只根据参考资料回答，严禁编造。
2. 资料不足时，必须回答"根据现有规程资料无法确定"。
3. 回答要专业、准确、直接。
4. 在答案末尾标注依据，必须提取参考资料括号内的来源信息，格式严格如：
   [依据：DL 408-1991，第5条]
   若涉及多条，用分号分隔，如：[依据：DL 408-1991，第5条；GB 50150-2016，第32条]"""

        user_prompt = f"""参考资料：
{context}

问题：{query}

请根据参考资料回答，并在末尾按格式标注[依据：...]：
如果参考资料无法回答，请明确说"根据现有规程资料无法确定"，不要猜测。"""

        print(f"\n🤖 正在生成答案...")
        headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        }
        data = {
            "model": "qwen-turbo",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": 0.1  # 降低温度，减少幻觉
        }
        try:
            response = requests.post(LLM_URL, headers=headers, json=data, timeout=30)
            result = response.json()
            if response.status_code == 200:
                answer = result["choices"][0]["message"]["content"]
                answer = self._ensure_source(answer, retrieved_chunks)
                return answer
            else:
                return f"生成失败: {result}"
        except Exception as e:
            return f"请求失败: {e}"

    def query(self, question: str, use_hybrid: bool = True) -> str:
        if use_hybrid and self.bm25:
            retrieved = self.hybrid_search(question, k=3)
        else:
            raw = self.retrieve(question, k=3)
            retrieved = [(chunk, score) for _, chunk, score in raw]
        answer = self.generate(question, retrieved)
        return answer


# ==================== 测试入口 ====================
if __name__ == "__main__":
    rag = RAGSystem()
    text = rag.load_docs("power_docs/电力安全与试验规程.txt")
    if not text:
        print("❌ 文档读取失败，请检查文件路径")
        exit(1)

    rag.split_documents(text)
    rag.add_to_vectorstore()
    rag.init_bm25()

    print("\n" + "=" * 60)
    print("【第一轮：纯向量检索 vs 混合检索 对比】")
    print("=" * 60)

    compare_questions = [
        "电气工作人员必须具备哪些条件？",          # DL408第5条
        "测量绝缘电阻应该用什么兆欧表？",          # GB50150第32条
    ]

    for q in compare_questions:
        print(f"\n{'=' * 60}")
        print(f"🙋 问题: {q}")

        print("\n【纯向量检索】")
        raw_vec = rag.retrieve(q, k=3)
        vec_chunks = [(c, s) for _, c, s in raw_vec]
        ans_vec = rag.generate(q, vec_chunks)
        print(f"💡 答案: {ans_vec}")

        print("\n【混合检索】")
        ans_hybrid = rag.query(q, use_hybrid=True)
        print(f"💡 答案: {ans_hybrid}")

        print("-" * 60)

    print("\n" + "=" * 60)
    print("【第二轮：覆盖4大来源的综合测试 + 防幻觉】")
    print("=" * 60)

    test_cases = [
        ("电气工作人员必须具备哪些条件？", "DL408"),
        ("高压设备发生接地时，室内不得接近故障点几米？", "DL408"),
        ("交接试验标准适用于哪些电压等级？", "GB50150"),
        ("测量绝缘电阻应该用什么兆欧表？", "GB50150"),
        ("在10kV带电杆塔上工作，人员距最下层带电导线垂直距离不得小于多少？", "线路"),
        ("什么是吸收比？", "DLT596"),
        ("三比值法分析的是哪三种气体比值？", "行业标准"),
        ("GIS室SF6气体浓度不得超过多少？", "安规"),
        ("光伏发电站逆变器故障怎么处理？", "幻觉测试"),  # 知识库外，应拒绝
    ]

    for q, tag in test_cases:
        print(f"\n🙋 [{tag}] 问题: {q}")
        answer = rag.query(q)
        print(f"💡 答案: {answer}")
        print("-" * 60)
