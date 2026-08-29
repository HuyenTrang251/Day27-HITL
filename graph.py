"""
graph.py - LangGraph Workflow với Human-in-the-Loop (HITL), Confidence Routing và Audit Logging
"""
import os
import json
from typing import TypedDict, Optional, Dict, Any, List
from datetime import datetime
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from models import AuditEntry

LOG_FILE_PATH = os.path.join(os.path.dirname(__file__), "audit_log.json")


# ==========================================
# Bước 1: Định nghĩa GraphState
# ==========================================
class GraphState(TypedDict, total=False):
    customer_id: str
    proposed_action: str
    confidence_score: float
    reasoning: str
    human_decision: Optional[str]
    # Dữ liệu khách hàng bổ sung (tùy chọn phục vụ tính toán/giao diện)
    toi: Optional[float]
    churn_probability: Optional[float]
    details: Optional[str]


# ==========================================
# Helper: Ghi Audit Log (Không ghi đè lịch sử)
# ==========================================
def append_audit_log(entry: AuditEntry, filepath: str = LOG_FILE_PATH) -> None:
    """Đọc audit entries hiện có, append AuditEntry mới và lưu lại."""
    entries: List[Dict[str, Any]] = []
    if os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if content:
                    entries = json.loads(content)
                    if not isinstance(entries, list):
                        entries = [entries]
        except Exception as e:
            print(f"[Warning] Không thể đọc {filepath}: {e}. Tạo mới danh sách.")
            entries = []

    entries.append(entry.model_dump())

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2, ensure_ascii=False)


def load_audit_log(filepath: str = LOG_FILE_PATH) -> List[Dict[str, Any]]:
    """Đọc toàn bộ lịch sử audit log."""
    if not os.path.exists(filepath):
        return []
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read().strip()
            if not content:
                return []
            data = json.loads(content)
            return data if isinstance(data, list) else [data]
    except Exception:
        return []


# ==========================================
# Bước 2: Implement Agent Reasoning Node
# ==========================================
def evaluate_customer(state: GraphState) -> Dict[str, Any]:
    """
    Node đánh giá rủi ro khách hàng rời bỏ (churn risk) và đề xuất action kèm reasoning & confidence.
    Nếu input đã chỉ định sẵn proposed_action và confidence_score (ví dụ từ kịch bản test),
    node sẽ tôn trọng các giá trị đó.
    """
    customer_id = state.get("customer_id", "CUST_DEFAULT")
    toi = state.get("toi", 20_000_000.0)
    churn_prob = state.get("churn_probability", 0.4)

    # Nếu state đã được gán sẵn action/confidence từ kịch bản thử nghiệm
    if "proposed_action" in state and "confidence_score" in state and "reasoning" in state:
        return {
            "customer_id": customer_id,
            "proposed_action": state["proposed_action"],
            "confidence_score": float(state["confidence_score"]),
            "reasoning": state["reasoning"],
            "human_decision": state.get("human_decision", None)
        }

    # Logic Agent Reasoning dựa trên TOI & Churn Probability
    if churn_prob > 0.7:
        proposed_action = "increase_credit_limit"
        confidence_score = 0.96
        reasoning = (
            f"Khách hàng {customer_id} có tỷ lệ churn cao ({churn_prob*100:.1f}%) "
            f"và TOI đạt {toi:,.0f} VND. Đề xuất tăng hạn mức tín dụng để cải thiện giữ chân khách hàng."
        )
    elif churn_prob > 0.3:
        proposed_action = "send_email"
        confidence_score = 0.92
        reasoning = (
            f"Khách hàng {customer_id} có tỷ lệ churn trung bình ({churn_prob*100:.1f}%). "
            f"Không yêu cầu can thiệp tài chính rủi ro cao, đề xuất gửi email chăm sóc."
        )
    else:
        proposed_action = "send_email"
        confidence_score = 0.82  # Điểm thấp dưới ngưỡng threshold để kiểm tra Escalation
        reasoning = (
            f"Khách hàng {customer_id} có tỷ lệ churn thấp ({churn_prob*100:.1f}%), "
            f"nhưng dữ liệu tương tác chưa đủ nhất quán nên độ tin cậy đánh giá chỉ đạt mức trung bình."
        )

    return {
        "customer_id": customer_id,
        "proposed_action": proposed_action,
        "confidence_score": float(confidence_score),
        "reasoning": reasoning,
        "human_decision": None
    }


# ==========================================
# Bước 3: Implement Confidence Routing & Hard Rules
# Mental Model: Risk Policy Override (Hard Rule) > Confidence Threshold
# Phân luồng: Auto-Execution Path vs Human-Review / Escalation Path
# ==========================================
def route_action(state: GraphState) -> str:
    """
    Conditional edge phân loại luồng dựa trên phân cấp quyết định:
    1. Hard Policy Rule (Ưu tiên cao nhất - Risk Policy Override):
       - Nếu action là hành động nhạy cảm/tài chính rủi ro cao ('increase_credit_limit'),
         LUÔN chuyển sang Human-Review Path ('execute_high_risk_action') bất kể confidence score.
    2. Confidence Threshold (Áp dụng khi không vi phạm Hard Policy):
       - Rule 2 (Auto-Execution Path): Nếu confidence_score >= 0.85 & action rủi ro thấp -> 'execute_low_risk_action'.
       - Rule 3 (Escalation / Human-Review Path): Nếu confidence_score < 0.85 -> chuyển sang
         'execute_high_risk_action' (bản chất là Escalation do độ tin cậy thấp cần người kiểm tra).
    """
    action = state.get("proposed_action", "")
    confidence = float(state.get("confidence_score", 0.0))

    # 1. Hard Policy Rule: Không cho phép LLM bypass các hành động tài chính trọng yếu
    if "increase_credit_limit" in action or action == "increase_credit_limit":
        return "execute_high_risk_action"

    # 2. Confidence Threshold Routing
    if confidence >= 0.85:
        return "execute_low_risk_action"  # Auto-execution path

    # 3. Escalation path (khi confidence chưa đạt ngưỡng an toàn 0.85)
    return "execute_high_risk_action"  # Human-review / Escalation path


# ==========================================
# Bước 4 & 6: Action Execution Nodes & Audit Log
# ==========================================
def execute_low_risk_action(state: GraphState) -> Dict[str, Any]:
    """
    Auto-Execution Path Node:
    Tự động thực thi các hành động thỏa mãn điều kiện an toàn và ghi nhận vào audit log.
    """
    action = state.get("proposed_action", "send_email")
    confidence = float(state.get("confidence_score", 1.0))

    entry = AuditEntry(
        agent_id="churn-risk-agent",
        action=action,
        confidence=confidence,
        reviewer_id="system",
        decision="auto_executed"
    )
    append_audit_log(entry)

    return {
        "human_decision": "auto_executed"
    }


def execute_high_risk_action(state: GraphState) -> Dict[str, Any]:
    """
    Human-Review / Escalation Path Execution Node:
    Node này được cấu hình `interrupt_before`. Graph sẽ TẠM DỪNG ngay trước khi node này chạy.
    Khi con người đưa ra quyết định (Approve / Reject / Edit) trên UI và resume graph,
    node này sẽ được thực thi để:
    - Approve: Thực thi proposed action ban đầu.
    - Reject: Hủy bỏ (Abort) hành động, không tạo side-effect.
    - Edit: Thực thi action đã được con người chỉnh sửa tham số.
    - Ghi nhận đầy đủ vết duyệt vào Audit Trail.
    """
    decision = state.get("human_decision", "reject")
    action = state.get("proposed_action", "unknown")
    confidence = float(state.get("confidence_score", 0.0))

    # Ghi nhận vào Audit Trail
    entry = AuditEntry(
        agent_id="churn-risk-agent",
        action=action,
        confidence=confidence,
        reviewer_id="operator_01",
        decision=decision
    )
    append_audit_log(entry)

    return {
        "human_decision": decision
    }



# ==========================================
# Bước 4: Compile Graph với Interrupts & MemorySaver
# ==========================================
def build_hitl_graph(checkpointer: Optional[MemorySaver] = None):
    """
    Khởi tạo và compile StateGraph với checkpointer MemorySaver và interrupt_before.
    """
    builder = StateGraph(GraphState)

    # Thêm các nodes
    builder.add_node("evaluate_customer", evaluate_customer)
    builder.add_node("execute_low_risk_action", execute_low_risk_action)
    builder.add_node("execute_high_risk_action", execute_high_risk_action)

    # Thiết lập entry point
    builder.set_entry_point("evaluate_customer")

    # Thêm conditional routing edge
    builder.add_conditional_edges(
        "evaluate_customer",
        route_action,
        {
            "execute_low_risk_action": "execute_low_risk_action",
            "execute_high_risk_action": "execute_high_risk_action"
        }
    )

    # Nối các node kết thúc
    builder.add_edge("execute_low_risk_action", END)
    builder.add_edge("execute_high_risk_action", END)

    if checkpointer is None:
        checkpointer = MemorySaver()

    compiled_graph = builder.compile(
        checkpointer=checkpointer,
        interrupt_before=["execute_high_risk_action"]
    )
    return compiled_graph
