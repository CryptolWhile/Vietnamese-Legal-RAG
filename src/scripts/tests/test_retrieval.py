import sys
import os

# Thêm thư mục gốc vào sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

from src.tools.retrieval_tools import hybrid_search_tool

def test_retrieval(query: str):
    print("="*80)
    print(f"CÂU HỎI TRUY VẤN: {query}")
    print("="*80)
    
    print("\n>> ĐANG CHẠY HYBRID SEARCH (Kết hợp Semantic Vector + BM25 Keyword)...")
    try:
        # Gọi thẳng tool mà không cần LLM
        docs_json = hybrid_search_tool.invoke({"query": query, "k": 3})
        
        import json
        docs = json.loads(docs_json)
        
        print(f"\n Đã tìm thấy {len(docs)} đoạn văn bản luật phù hợp nhất:\n")
        
        for i, doc in enumerate(docs, 1):
            metadata = doc.get("metadata", {})
            doc_id = metadata.get("doc_id", "Unknown")
            print(f"--- Kết quả {i} (Mã văn bản: {doc_id}) ---")
            # In ra 300 ký tự đầu tiên để xem trước
            content = doc.get("page_content", "")
            preview = content[:300].replace("\n", " ") + "..."
            print(f"{preview}\n")
            
    except Exception as e:
        print(f"\n Lỗi khi tìm kiếm: {e}")

if __name__ == "__main__":
    test_retrieval("Luật Đất đai quy định thế nào về việc thu hồi đất nông nghiệp?")
