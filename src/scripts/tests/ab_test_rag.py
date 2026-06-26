import sys
import os

# Thêm thư mục gốc vào sys.path để import được các module trong src/
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

from src.agents.orchestrator import agent
from src.llm import get_llm
from langchain_core.messages import HumanMessage

def run_ab_test(question: str):
    print("="*80)
    print(f"CÂU HỎI: {question}")
    print("="*80)

    # -------------------------------------------------------------------------
    # MÔ HÌNH B: CHỈ DÙNG LLM GỐC (KHÔNG CÓ RAG)
    # -------------------------------------------------------------------------
    print("\n" + "-"*40)
    print(">> MÔ HÌNH B: CHỈ DÙNG LLM (KHÔNG RAG)")
    print("-"*40)
    llm = get_llm()
    try:
        raw_response = llm.invoke([HumanMessage(content=question)])
        print(raw_response.content)
    except Exception as e:
        print(f" Lỗi khi chạy Base LLM: {e}")

    # -------------------------------------------------------------------------
    # MÔ HÌNH A: DÙNG ORCHESTRATOR AGENT (CÓ AGENTIC RAG)
    # -------------------------------------------------------------------------
    print("\n" + "-"*40)
    print(">> MÔ HÌNH A: ORCHESTRATOR AGENT (CÓ TÌM KIẾM LUẬT)")
    print("-"*40)
    try:
        # Gọi Agent từ DeepAgents. 
        # DeepAgents (LangGraph) yêu cầu thread_id để lưu MemorySaver
        config = {"configurable": {"thread_id": "test_session_123"}}
        response = agent.invoke({"messages": [HumanMessage(content=question)]}, config=config)
        
        # In ra câu trả lời cuối cùng từ state
        if "messages" in response and len(response["messages"]) > 0:
            print(response["messages"][-1].content)
        else:
            print(response)
    except Exception as e:
        print(f" Lỗi khi chạy Agent: {e}")

    print("\n" + "="*80)

if __name__ == "__main__":
    # Câu hỏi test (có thể yêu cầu tính thời sự hoặc chi tiết để làm khó LLM gốc)
    test_query = "Luật đất đai mới nhất quy định thế nào về việc bồi thường khi nhà nước thu hồi đất nông nghiệp?"
    run_ab_test(test_query)
