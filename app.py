import gradio as gr
import os
from rag_system import RAGSystem  # 你的核心系统

# 初始化（全局只加载一次）
rag = RAGSystem()
text = rag.load_docs("power_docs/电力安全与试验规程.txt")
rag.split_documents(text)
rag.add_to_vectorstore()
rag.init_bm25()
print("✅ 系统加载完成，服务启动中...")


def answer_question(question: str):
    if not question or len(question.strip()) < 2:
        return "请输入问题", ""
    
    # 获取答案
    result = rag.query(question, use_hybrid=True)
    
    # 同时获取检索到的chunk，用于展示"参考依据"
    retrieved = rag.hybrid_search(question, k=3)
    sources_md = "### 📚 参考规程\n"
    for i, (chunk, score) in enumerate(retrieved, 1):
        src = chunk.get("source", "未知来源")
        sources_md += f"**{i}. {chunk['id']}**（RRF: {score:.3f}）  \n"
        sources_md += f"<small>来源：{src}</small>\n\n"
    
    return result, sources_md


with gr.Blocks(title="电力规程智能问答系统") as demo:
    gr.Markdown("""
    # ⚡ PowerRAG：电力规程智能问答系统
    
    基于混合检索（向量检索 + BM25 + RRF融合）的电力行业RAG系统，
    覆盖《电业安全工作规程》(DL 408)、《电气设备交接试验标准》(GB 50150)等50条真实规程。
    
    **特点：答案可追溯，标注真实国标来源。**
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            question_input = gr.Textbox(
                label="请输入电力规程相关问题",
                placeholder="例如：电气工作人员必须具备哪些条件？",
                lines=2
            )
            submit_btn = gr.Button("🔍 查询", variant="primary")
            
            # 示例问题，一键填入
            gr.Examples(
                examples=[
                    "电气工作人员必须具备哪些条件？",
                    "高压设备发生接地时，室内不得接近故障点几米？",
                    "测量绝缘电阻应该用什么兆欧表？",
                    "GIS室SF6气体浓度不得超过多少？",
                    "什么是吸收比？",
                ],
                inputs=question_input,
                label="📌 快速测试示例"
            )
        
        with gr.Column(scale=2):
            answer_output = gr.Markdown(label="💡 答案")
            sources_output = gr.Markdown(label="参考来源")
    
    submit_btn.click(
        fn=answer_question,
        inputs=question_input,
        outputs=[answer_output, sources_output]
    )
    
    # 回车也能提交
    question_input.submit(
        fn=answer_question,
        inputs=question_input,
        outputs=[answer_output, sources_output]
    )

if __name__ == "__main__":
    demo.launch(share=False)  # 本地运行
    # 如果你想生成公网链接（24小时有效），改成 share=True
    # demo.launch(share=True)
