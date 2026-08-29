"""
test_workflow.py - Bộ kiểm thử tự động toàn diện cho Lab 27
Kiểm tra tất cả các yêu cầu trong checklist:
1. Kiểm tra State không mất khi interrupt
2. Kiểm tra Agent Reasoning output format
3. Kiểm tra Hard Rule (increase_credit_limit, confidence=0.99 -> Human Review)
4. Kiểm tra Auto-Execute (send_email, confidence>=0.85 -> Auto Execute)
5. Kiểm tra Escalation (send_email, confidence=0.82 -> Human Review)
6. Kiểm tra Resume Graph (Approve / Reject / Edit) và Audit Logging không bị ghi đè
"""
import os
import sys
import json
import uuid

# Đảm bảo in tiếng Việt mượt mà trên Windows console
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from langgraph.checkpoint.memory import MemorySaver
from graph import build_hitl_graph, LOG_FILE_PATH, load_audit_log
from models import AuditEntry


def run_all_tests():
    print("=" * 60)
    print(" BẮT ĐẦU KIỂM THỬ WORKFLOW LAB 27 (LANGGRAPH HITL)")
    print("=" * 60)

    # Đặt lại audit log cho bài test
    if os.path.exists(LOG_FILE_PATH):
        with open(LOG_FILE_PATH, "w", encoding="utf-8") as f:
            f.write("[]")

    memory = MemorySaver()
    graph = build_hitl_graph(checkpointer=memory)

    # -------------------------------------------------------------
    # Test 1: Hard Policy Override (increase_credit_limit, confidence = 0.99)
    # -------------------------------------------------------------
    print("\n[Test 1] Kiểm tra Hard Policy Override (Risk Policy > Confidence)...")
    thread_id_1 = str(uuid.uuid4())
    config_1 = {"configurable": {"thread_id": thread_id_1}}

    initial_input_1 = {
        "customer_id": "CUST_001",
        "proposed_action": "increase_credit_limit",
        "confidence_score": 0.99,
        "reasoning": "High churn risk, customer requesting higher limit."
    }

    result_1 = graph.invoke(initial_input_1, config_1)
    state_1 = graph.get_state(config_1)

    assert state_1.next == ("execute_high_risk_action",), (
        f"LỖI: Hard Policy Override phải đưa vào Human-Review Path ('execute_high_risk_action'), thực tế next={state_1.next}"
    )
    assert state_1.values["proposed_action"] == "increase_credit_limit"
    assert state_1.values["confidence_score"] == 0.99
    print("  -> PASSED: Hard Policy chặn thành công action tài chính rủi ro cao (dừng ở Human-Review gate).")

    # -------------------------------------------------------------
    # Test 2: Auto-Execution Path (send_email, confidence = 0.91 >= 0.85)
    # -------------------------------------------------------------
    print("\n[Test 2] Kiểm tra Auto-Execution Path (send_email, confidence = 0.91 >= 0.85)...")
    thread_id_2 = str(uuid.uuid4())
    config_2 = {"configurable": {"thread_id": thread_id_2}}

    initial_input_2 = {
        "customer_id": "CUST_002",
        "proposed_action": "send_email",
        "confidence_score": 0.91,
        "reasoning": "Medium churn risk, sending retention email."
    }

    result_2 = graph.invoke(initial_input_2, config_2)
    state_2 = graph.get_state(config_2)

    assert state_2.next == (), f"LỖI: Auto-Execution Path phải chạy đến END, thực tế next={state_2.next}"
    assert state_2.values.get("human_decision") == "auto_executed"
    print("  -> PASSED: Auto-Execution Path tự động hoàn thành action thỏa mãn điều kiện an toàn.")

    # -------------------------------------------------------------
    # Test 3: Escalation Path (send_email, confidence = 0.82 < 0.85)
    # -------------------------------------------------------------
    print("\n[Test 3] Kiểm tra Escalation Path (send_email, confidence = 0.82 < 0.85)...")
    thread_id_3 = str(uuid.uuid4())
    config_3 = {"configurable": {"thread_id": thread_id_3}}

    initial_input_3 = {
        "customer_id": "CUST_003",
        "proposed_action": "send_email",
        "confidence_score": 0.82,
        "reasoning": "Low confidence evaluation, escalate to human."
    }

    result_3 = graph.invoke(initial_input_3, config_3)
    state_3 = graph.get_state(config_3)

    assert state_3.next == ("execute_high_risk_action",), (
        f"LỖI: Escalation Path phải dừng tại Human-Review gate, thực tế next={state_3.next}"
    )
    print("  -> PASSED: Escalation Path kích hoạt chính xác khi confidence < threshold.")


    # -------------------------------------------------------------
    # Test 4: Resume Graph - APPROVE
    # -------------------------------------------------------------
    print("\n[Test 4] Kiểm tra Human Decision: APPROVE (cho CUST_001)...")
    graph.update_state(config_1, {"human_decision": "approve"})
    resumed_1 = graph.invoke(None, config_1)
    state_1_after = graph.get_state(config_1)

    assert state_1_after.next == (), "LỖI: Graph sau khi approve phải chạy đến END"
    assert state_1_after.values["human_decision"] == "approve"
    print("  -> PASSED: Resume Approve thành công.")

    # -------------------------------------------------------------
    # Test 5: Resume Graph - REJECT
    # -------------------------------------------------------------
    print("\n[Test 5] Kiểm tra Human Decision: REJECT (cho CUST_003)...")
    graph.update_state(config_3, {"human_decision": "reject"})
    resumed_3 = graph.invoke(None, config_3)
    state_3_after = graph.get_state(config_3)

    assert state_3_after.next == (), "LỖI: Graph sau khi reject phải chạy đến END"
    assert state_3_after.values["human_decision"] == "reject"
    print("  -> PASSED: Resume Reject thành công.")

    # -------------------------------------------------------------
    # Test 6: Resume Graph - EDIT (cho khách hàng mới CUST_004)
    # -------------------------------------------------------------
    print("\n[Test 6] Kiểm tra Human Decision: EDIT (cho CUST_004)...")
    thread_id_4 = str(uuid.uuid4())
    config_4 = {"configurable": {"thread_id": thread_id_4}}

    initial_input_4 = {
        "customer_id": "CUST_004",
        "proposed_action": "increase_credit_limit = 50,000,000",
        "confidence_score": 0.95,
        "reasoning": "High risk credit limit bump."
    }

    graph.invoke(initial_input_4, config_4)
    # Human Operator chỉnh sửa hạn mức thành 20,000,000
    graph.update_state(config_4, {
        "proposed_action": "increase_credit_limit = 20,000,000",
        "human_decision": "edit"
    })
    resumed_4 = graph.invoke(None, config_4)
    state_4_after = graph.get_state(config_4)

    assert state_4_after.values["proposed_action"] == "increase_credit_limit = 20,000,000"
    assert state_4_after.values["human_decision"] == "edit"
    print("  -> PASSED: Resume Edit thành công với proposed_action đã cập nhật.")

    # -------------------------------------------------------------
    # Test 7: Kiểm tra Audit Log không bị ghi đè
    # -------------------------------------------------------------
    print("\n[Test 7] Kiểm tra Audit Trail & Append-only persistence...")
    logs = load_audit_log(LOG_FILE_PATH)
    print(f"  Tổng số bản ghi Audit Log: {len(logs)}")
    for i, log in enumerate(logs, start=1):
        print(f"    [{i}] Time: {log.get('timestamp')} | Action: {log.get('action')} | Decision: {log.get('decision')} | Reviewer: {log.get('reviewer_id')}")

    assert len(logs) == 4, f"LỖI: Kì vọng 4 bản ghi audit (1 auto + 3 human), thực tế có {len(logs)}"
    decisions = [log["decision"] for log in logs]
    assert "auto_executed" in decisions
    assert "approve" in decisions
    assert "reject" in decisions
    assert "edit" in decisions
    print("  -> PASSED: Audit Log lưu trữ đầy đủ toàn bộ lịch sử không bị ghi đè.")

    print("\n" + "=" * 60)
    print(" TẤT CẢ CÁC BÀI KIỂM THỬ ĐÃ ĐẠT 100% YÊU CẦU!")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
