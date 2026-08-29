"""
app.py - Streamlit Interface cho LangGraph Human-in-the-Loop (HITL) Workflow
Đánh giá Churn Risk, Quản trị Human Approval (Approve / Reject / Edit) và Audit Logging
"""
import streamlit as st
import json
import os
import uuid
import pandas as pd
from datetime import datetime

from graph import (
    build_hitl_graph,
    LOG_FILE_PATH,
    load_audit_log,
    GraphState
)
from langgraph.checkpoint.memory import MemorySaver

# Cấu hình giao diện Streamlit
st.set_page_config(
    page_title="Lab 27: Customer Churn Risk - Human-in-the-Loop",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS cho phong cách hiện đại, tinh gọn
st.markdown("""
<style>
    .main-header {
        font-size: 2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .action-card {
        background-color: #F8FAFC;
        border-radius: 12px;
        padding: 24px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        margin-bottom: 20px;
    }
    .badge-high-risk {
        background-color: #FEE2E2;
        color: #991B1B;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-low-risk {
        background-color: #DCFCE7;
        color: #166534;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-auto {
        background-color: #E0E7FF;
        color: #3730A3;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)


# =========================================================
# Khởi tạo Graph & Checkpointer trong session_state
# =========================================================
if "memory" not in st.session_state:
    st.session_state.memory = MemorySaver()

if "graph" not in st.session_state:
    st.session_state.graph = build_hitl_graph(checkpointer=st.session_state.memory)

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "last_status_message" not in st.session_state:
    st.session_state.last_status_message = None


# =========================================================
# Header
# =========================================================
st.markdown("<div class='main-header'>🛡️ LangGraph HITL: Customer Churn Risk & Approval Dashboard</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-header'>Lab 27 - Human-in-the-Loop Workflow kết hợp Agent Reasoning, Confidence Routing, Hard Policy Rules và Audit Trail.</div>", unsafe_allow_html=True)

# Sidebar: Lựa chọn kịch bản & Thông tin cấu hình
with st.sidebar:
    st.header("⚙️ Phân Luồng Nghiệp Vụ (Mental Model)")
    st.info("""
    **Thứ tự ưu tiên quyết định:**
    1. 🔒 **Hard Policy Override:** Hành động tài chính nhạy cảm (`increase_credit_limit`) **LUÔN** vào **Human-Review Path**.
    2. ⚡ **Auto-Execution Path:** `confidence >= 0.85` & hành động rủi ro thấp.
    3. ⚠️ **Escalation Path:** `confidence < 0.85` -> Chuyển sang **Human-Review Path** do thiếu độ tin cậy.
    """)

    st.subheader("🎯 Kịch bản mẫu (Quick Presets)")
    preset = st.radio(
        "Chọn kịch bản kiểm thử:",
        options=[
            "Kịch bản 1: Hard Policy Override (Tăng hạn mức, Conf 0.96) -> Human-Review Path",
            "Kịch bản 2: Auto-Execution Path (Gửi Email, Conf 0.92 >= 0.85) -> Tự động thực thi",
            "Kịch bản 3: Escalation Path (Gửi Email, Conf 0.82 < 0.85) -> Escalate sang Review",
            "Tùy chỉnh khách hàng (Custom Input)"
        ]
    )


    st.divider()
    st.caption(f"Session Thread ID: `{st.session_state.thread_id}`")
    if st.button("🔄 Tạo phiên làm việc mới (New Thread)", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.last_status_message = "Đã khởi tạo Thread ID mới."
        st.rerun()


# =========================================================
# Giao diện chính: 2 Cột
# =========================================================
col_left, col_right = st.columns([1.1, 0.9], gap="large")

with col_left:
    st.subheader("1. Đánh giá Khách hàng (Customer Evaluation)")

    with st.form("customer_input_form"):
        if "Kịch bản 1" in preset:
            default_id = "CUST_HIGH_01"
            default_toi = 85_000_000.0
            default_churn = 0.85
            default_action = "increase_credit_limit"
            default_conf = 0.96
            default_reason = "Customer has high churn probability and increasing the credit limit may improve retention."
        elif "Kịch bản 2" in preset:
            default_id = "CUST_LOW_02"
            default_toi = 25_000_000.0
            default_churn = 0.45
            default_action = "send_email"
            default_conf = 0.92
            default_reason = "Customer has moderate churn probability and no high-risk financial action is required."
        elif "Kịch bản 3" in preset:
            default_id = "CUST_ESC_03"
            default_toi = 15_000_000.0
            default_churn = 0.20
            default_action = "send_email"
            default_conf = 0.82
            default_reason = "Customer has low churn probability but uncertain engagement signals require human oversight."
        else:
            default_id = "CUST_999"
            default_toi = 30_000_000.0
            default_churn = 0.50
            default_action = "send_email"
            default_conf = 0.80
            default_reason = "Đánh giá tùy chỉnh theo thông số người dùng nhập."

        c1, c2 = st.columns(2)
        with c1:
            cust_id = st.text_input("Mã khách hàng (Customer ID)", value=default_id)
            toi_val = st.number_input("Total Operating Income (TOI - VND)", value=float(default_toi), step=1_000_000.0, format="%.0f")
        with c2:
            churn_val = st.slider("Xác suất rời bỏ (Churn Probability)", min_value=0.0, max_value=1.0, value=float(default_churn), step=0.05)
            action_choice = st.selectbox(
                "Đề xuất hành động (Proposed Action)",
                options=["increase_credit_limit", "send_email", "offer_discount_voucher"],
                index=0 if default_action == "increase_credit_limit" else 1
            )

        conf_val = st.slider("Độ tin cậy đề xuất (Confidence Score)", min_value=0.0, max_value=1.0, value=float(default_conf), step=0.01)
        reason_text = st.text_area("Lý do đánh giá (Agent Reasoning)", value=default_reason, height=70)

        submit_btn = st.form_submit_button("🚀 Chạy Workflow Đánh Giá (Invoke Graph)", use_container_width=True, type="primary")

    if submit_btn:
        # Chuẩn bị input và config
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        input_data = {
            "customer_id": cust_id,
            "toi": toi_val,
            "churn_probability": churn_val,
            "proposed_action": action_choice,
            "confidence_score": conf_val,
            "reasoning": reason_text
        }

        # Chạy invoke graph
        st.session_state.graph.invoke(input_data, config)
        st.session_state.last_status_message = f"Đã chạy đánh giá cho khách hàng {cust_id}."
        st.rerun()

    # Kiểm tra trạng thái hiện tại của Graph
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    current_state = st.session_state.graph.get_state(config)

    st.divider()
    st.subheader("2. Human-in-the-Loop Review Interface")

    if current_state and current_state.values:
        state_values = current_state.values
        is_interrupted = len(current_state.next) > 0 and current_state.next[0] == "execute_high_risk_action"

        if is_interrupted:
            st.warning("⚠️ **Workflow đang TẠM DỪNG (Interrupted):** Hành động này cần Human Operator kiểm duyệt trước khi thực thi!")

            action_val = state_values.get("proposed_action", "")
            conf_val = state_values.get("confidence_score", 0.0)
            reason_val = state_values.get("reasoning", "")
            c_id = state_values.get("customer_id", "N/A")

            # Render Action Card
            st.markdown(f"""
            <div class="action-card">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
                    <span style="font-size: 1.15rem; font-weight: 700;">📋 Action Card: {c_id}</span>
                    <span class="badge-high-risk">PENDING HUMAN APPROVAL</span>
                </div>
                <p><b>Proposed Action:</b> <code style="font-size: 1rem; color: #B91C1C;">{action_val}</code></p>
                <p><b>Confidence Score:</b> <b>{conf_val:.2f}</b> / 1.00</p>
                <p><b>Reasoning:</b> <i>{reason_val}</i></p>
            </div>
            """, unsafe_allow_html=True)

            # Các nút hành động: Approve, Reject, Edit
            st.markdown("#### Quyết định của người duyệt (Human Decision):")
            col_app, col_rej, col_edt = st.columns(3)

            with col_app:
                if st.button("✅ Approve", use_container_width=True, type="primary"):
                    st.session_state.graph.update_state(config, {"human_decision": "approve"})
                    st.session_state.graph.invoke(None, config)
                    st.success(f"Đã duyệt (Approve) thành công hành động cho {c_id}!")
                    st.rerun()

            with col_rej:
                if st.button("❌ Reject", use_container_width=True):
                    st.session_state.graph.update_state(config, {"human_decision": "reject"})
                    st.session_state.graph.invoke(None, config)
                    st.error(f"Đã từ chối (Reject) hành động cho {c_id}. Action đã bị hủy bỏ!")
                    st.rerun()

            with col_edt:
                edit_expander = st.expander("✏️ Chỉnh sửa (Edit Action)")
                with edit_expander:
                    edited_action_input = st.text_input(
                        "Chỉnh sửa nội dung Proposed Action:",
                        value=f"{action_val} = 20,000,000" if action_val == "increase_credit_limit" else f"{action_val}_custom_offer"
                    )
                    if st.button("💾 Xác nhận Edit & Tiếp tục", use_container_width=True):
                        st.session_state.graph.update_state(
                            config,
                            {
                                "proposed_action": edited_action_input,
                                "human_decision": "edit"
                            }
                        )
                        st.session_state.graph.invoke(None, config)
                        st.info(f"Đã cập nhật action thành '{edited_action_input}' và thực thi.")
                        st.rerun()

        else:
            # Workflow đã kết thúc hoặc được auto-execute
            decision = state_values.get("human_decision")
            action_val = state_values.get("proposed_action")
            c_id = state_values.get("customer_id")

            if decision == "auto_executed":
                st.success(f"⚡ **Auto-Executed:** Hành động `{action_val}` của khách hàng `{c_id}` đã được tự động thực thi do thỏa mãn điều kiện Low-risk và Confidence cao.")
            elif decision == "approve":
                st.success(f"✅ **Approved & Executed:** Hành động `{action_val}` của `{c_id}` đã được người duyệt chấp thuận.")
            elif decision == "reject":
                st.error(f"❌ **Rejected & Aborted:** Hành động `{action_val}` của `{c_id}` đã bị từ chối và hủy bỏ.")
            elif decision == "edit":
                st.info(f"✏️ **Edited & Executed:** Hành động `{action_val}` của `{c_id}` đã được người duyệt sửa đổi và thực thi.")
            else:
                st.info("Chưa có hành động nào đang chờ duyệt trong thread này.")
    else:
        st.info("💡 Hãy chọn kịch bản và nhấn nút **'Chạy Workflow Đánh Giá'** ở trên để bắt đầu.")


with col_right:
    st.subheader("3. 📜 Audit Trail (Lịch Sử Quyết Định)")

    logs = load_audit_log(LOG_FILE_PATH)

    # Thống kê nhanh
    total_logs = len(logs)
    auto_count = sum(1 for x in logs if x.get("decision") == "auto_executed")
    approve_count = sum(1 for x in logs if x.get("decision") == "approve")
    reject_count = sum(1 for x in logs if x.get("decision") == "reject")
    edit_count = sum(1 for x in logs if x.get("decision") == "edit")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Tổng Log", total_logs)
    m2.metric("Auto", auto_count)
    m3.metric("Approve", approve_count)
    m4.metric("Reject", reject_count)
    m5.metric("Edit", edit_count)

    st.markdown("<br>", unsafe_allow_html=True)

    if logs:
        # Đảo ngược danh sách để log mới nhất lên đầu
        df_logs = pd.DataFrame(list(reversed(logs)))
        st.dataframe(
            df_logs[["timestamp", "action", "confidence", "reviewer_id", "decision", "agent_id"]],
            use_container_width=True,
            height=380
        )
    else:
        st.caption("Chưa có bản ghi nào trong `audit_log.json`.")

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("🔄 Làm mới Audit Log", use_container_width=True):
            st.rerun()
    with col_btn2:
        if st.button("🗑️ Xóa sạch Audit Log", use_container_width=True):
            with open(LOG_FILE_PATH, "w", encoding="utf-8") as f:
                f.write("[]")
            st.rerun()
