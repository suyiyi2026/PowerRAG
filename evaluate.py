import json
from rag_system import RAGSystem

# ==================== 评估集 ====================
# 基于50条真实规程构造，覆盖4大来源 + 幻觉测试
EVAL_CASES = [
    # --- DL 408-1991（安全规程）---
    {"question": "电气工作人员必须具备哪些条件？", "target_id": "第5条", "type": "精准匹配"},
    {"question": "高压设备发生接地时，室内不得接近故障点几米？", "target_id": "第9条", "type": "精准匹配"},
    {"question": "工作票签发人能不能兼任工作负责人？", "target_id": "第18条", "type": "精准匹配"},
    
    # --- GB 50150-2016（交接试验）---
    {"question": "测量绝缘电阻应该用什么兆欧表？", "target_id": "第32条", "type": "精准匹配"},
    {"question": "交接试验标准适用于哪些电压等级？", "target_id": "第27条", "type": "语义变体"},  # 原文是"750kV及以下"
    
    # --- DL/T 596-2005（预防性试验）---
    {"question": "什么是吸收比？", "target_id": "第45条", "type": "术语"},
    {"question": "什么是极化指数？", "target_id": "第46条", "type": "术语"},
    
    # --- 线路/其他 ---
    {"question": "在10kV带电杆塔上工作，人员距最下层带电导线垂直距离不得小于多少？", "target_id": "第34条", "type": "精准匹配"},
    {"question": "GIS室SF6气体浓度不得超过多少？", "target_id": "第49条", "type": "精准匹配"},
    
    # --- 三比值法（跨标准关联）---
    {"question": "三比值法分析的是哪三种气体比值？", "target_id": "第50条", "type": "精准匹配"},

    # --- 混合检索优势题（语义变体+数字精确匹配）---
    {"question": "接地故障时，室内人员离故障点要保持多少距离？", "target_id": "第9条", "type": "语义变体"},
    {"question": "新人员进场干活，能不能直接单独巡视设备？", "target_id": "第39条", "type": "语义变体"},  # 原文"不得单独工作"

    # --- 幻觉测试（应拒绝或找不到）---
    {"question": "光伏发电站逆变器故障怎么处理？", "target_id": None, "type": "幻觉", "should_refuse": True},
    {"question": "风力发电机叶片断裂如何维修？", "target_id": None, "type": "幻觉", "should_refuse": True},
]

def check_hit(retrieved_ids, target_id):
    """Top-3中是否包含目标"""
    if target_id is None:
        return False
    return target_id in retrieved_ids[:3]

def main():
    print("=" * 60)
    print("【PowerRAG 检索效果评估】")
    print("=" * 60)
    
    # 初始化系统
    rag = RAGSystem()
    text = rag.load_docs("power_docs/电力安全与试验规程.txt")
    if not text:
        print("❌ 文档加载失败")
        return
    
    rag.split_documents(text)
    rag.add_to_vectorstore()
    rag.init_bm25()
    
    # 统计
    pure_vector_hits = 0
    hybrid_hits = 0
    refuse_count = 0
    total_valid = 0  # 不含幻觉测试
    
    results = []
    
    for case in EVAL_CASES:
        q = case["question"]
        target = case["target_id"]
        is_refuse_test = case.get("should_refuse", False)
        
        print(f"\n🙋 [{case['type']}] {q}")
        
        # 纯向量检索 Top-3 ID
        vec_raw = rag.retrieve(q, k=3)
        vec_ids = [c["id"] for _, c, _ in vec_raw]
        
        # 混合检索 Top-3 ID
        hybrid_raw = rag.hybrid_search(q, k=3)
        hybrid_ids = [c["id"] for c, _ in hybrid_raw]
        
        print(f"   纯向量 Top-3: {vec_ids}")
        print(f"   混合检索 Top-3: {hybrid_ids}")
        
        if is_refuse_test:
            # 检查答案是否包含拒绝关键词
            answer = rag.generate(q, hybrid_raw)
            refused = "无法确定" in answer or "未找到" in answer or "根据现有规程资料" in answer
            if refused:
                refuse_count += 1
                print(f"   ✅ 正确拒绝回答")
            else:
                print(f"   ⚠️ 未明确拒绝，答案: {answer[:60]}...")
            results.append({
                "question": q, "type": case["type"],
                "vector_top3": vec_ids, "hybrid_top3": hybrid_ids,
                "refused": refused if is_refuse_test else None
            })
        else:
            total_valid += 1
            v_hit = check_hit(vec_ids, target)
            h_hit = check_hit(hybrid_ids, target)
            if v_hit:
                pure_vector_hits += 1
            if h_hit:
                hybrid_hits += 1
            
            print(f"   目标: {target} | 纯向量命中: {'✅' if v_hit else '❌'} | 混合命中: {'✅' if h_hit else '❌'}")
            results.append({
                "question": q, "target": target, "type": case["type"],
                "vector_top3": vec_ids, "hybrid_top3": hybrid_ids,
                "vector_hit": v_hit, "hybrid_hit": h_hit
            })
    
    # ==================== 报告 ====================
    print("\n" + "=" * 60)
    print("【评估报告】")
    print("=" * 60)
    print(f"评估题目数: {total_valid} 道精准/语义题 + {len(EVAL_CASES)-total_valid} 道幻觉测试")
    print(f"\n📊 Top-3 召回率:")
    print(f"   纯向量检索: {pure_vector_hits}/{total_valid} = {pure_vector_hits/total_valid*100:.1f}%")
    print(f"   混合检索:   {hybrid_hits}/{total_valid} = {hybrid_hits/total_valid*100:.1f}%")
    
    if total_valid > 0:
        improvement = (hybrid_hits - pure_vector_hits) / total_valid * 100
        print(f"\n📈 混合检索相对提升: {improvement:+.1f} 个百分点")
    
    print(f"\n🛡️ 幻觉测试（拒绝回答）: {refuse_count}/{len(EVAL_CASES)-total_valid} 通过")
    
    # 保存JSON供后续分析
    with open("eval_result.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n💾 详细结果已保存至 eval_result.json")

if __name__ == "__main__":
    main()
