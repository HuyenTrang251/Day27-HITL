# Lab 27: Human-in-the-Loop (HITL) Customer Churn Risk Workflow với LangGraph và Streamlit

Dự án triển khai một hệ thống Agentic AI đánh giá nguy cơ rời bỏ dịch vụ của khách hàng (Customer Churn Risk) áp dụng mô hình **Human-in-the-Loop (HITL)**, kết hợp **Agent Reasoning**, **Confidence Routing**, **Hard Policy Rules**, giao diện phê duyệt **Streamlit** và hệ thống truy vết **Audit Logging**.

---

## 📂 1. Cấu trúc Thư mục

```text
d:/HT/AI_Vinuni/Lab27/
├── app.py                # Giao diện Streamlit UI, Action Card, Approve/Reject/Edit và Resume Graph logic
├── graph.py              # Định nghĩa GraphState, Agent Nodes, Routing logic, MemorySaver và Compilation
├── models.py             # Schema Pydantic AuditEntry phục vụ lưu trữ Audit Trail
├── audit_log.json        # File JSON lưu trữ toàn bộ lịch sử quyết định (append-only)
├── test_workflow.py      # Bộ test tự động 7 kịch bản kiểm tra toàn diện workflow
├── requirements.txt      # Khai báo các thư viện phụ thuộc
└── README.md             # Tài liệu chi tiết hướng dẫn và trả lời Reflection Questions
```

---

## 🚀 2. Cài đặt và Chạy ứng dụng

### 2.1. Cài đặt Dependencies
Cài đặt các gói thư viện cần thiết thông qua file `requirements.txt`:
```bash
pip install -r requirements.txt
```
*(Các thư viện chính: `langgraph`, `langchain`, `streamlit`, `pydantic`)*

### 2.2. Chạy Kiểm thử Tự động (Automated Verification)
Để kiểm tra tính toàn vẹn của workflow, persistence của state, logic routing và append-only audit log:
```bash
python test_workflow.py
```

### 2.3. Khởi chạy Giao diện Streamlit Dashboard
Khởi chạy web app Streamlit bằng lệnh:
```bash
streamlit run app.py
```
Ứng dụng sẽ tự động mở tại `http://localhost:8501`.

---

## ⚙️ 3. Kiến trúc Workflow & Quy tắc Nghiệp vụ

### 3.1. Sơ đồ Luồng Hoạt động (Workflow Architecture)
```text
                     [ Customer Data ]
                             │
                             ▼
                  [ evaluate_customer ]
           (proposed_action, confidence, reasoning)
                             │
                             ▼
                     [ route_action ]
                             │
             ┌───────────────┴────────────────┐
             │                                │
    (increase_credit_limit                   │ (Low-risk &
     hoặc Confidence < 0.85)                 │  Confidence >= 0.85)
             │                                │
             ▼                                ▼
[ execute_high_risk_action ]       [ execute_low_risk_action ]
  (INTERRUPT_BEFORE)                          │
             │                         (Auto-Execute)
             ▼                                │
   [ Streamlit Review UI ]                    ▼
   (Approve / Reject / Edit)            [ Audit Log ]
             │                                │
             ▼                                ▼
       [ Resume Graph ]                    [ END ]
             │
             ▼
       [ Audit Log ]
             │
             ▼
          [ END ]
```

### 3.2. Ngưỡng Confidence Threshold & Hard Policy Rules
1. **Confidence Threshold:** `0.85`.
2. **Rule 1 - Hard Policy Override:**
   - Nếu `proposed_action` là hành động rủi ro tài chính cao (ví dụ: `increase_credit_limit`), workflow **luôn bắt buộc dừng để Human Review** bất kể `confidence_score` của agent đạt bao nhiêu (kể cả 0.99). Điểm confidence không được phép bypass chính sách này.
3. **Rule 2 - Auto-Execute:**
   - Nếu `confidence_score >= 0.85` **VÀ** hành động là rủi ro thấp (ví dụ: `send_email`), workflow sẽ tự động thực thi tại node `execute_low_risk_action` và ghi nhận log với `decision: "auto_executed"`.
4. **Rule 3 - Escalate / Suggest:**
   - Nếu `confidence_score < 0.85` (kể cả với action rủi ro thấp như `send_email`), workflow chuyển tiếp sang `execute_high_risk_action` và tạm dừng chờ Human Review.

### 3.3. Cơ chế Approve, Reject và Edit trên Streamlit
- **State Checkpointing:** Sử dụng `MemorySaver()` và `interrupt_before=["execute_high_risk_action"]`. Dữ liệu khách hàng được bảo toàn nguyên vẹn trong memory xuyên suốt thời gian tạm dừng.
- **Quy trình tương tác:**
  - **Approve (Duyệt):** `graph.update_state(config, {"human_decision": "approve"})` $\rightarrow$ `graph.invoke(None, config)` để tiếp tục thực thi action ban đầu.
  - **Reject (Từ chối):** `graph.update_state(config, {"human_decision": "reject"})` $\rightarrow$ `graph.invoke(None, config)` để hủy bỏ hành động đề xuất.
  - **Edit (Chỉnh sửa):** Người vận hành điều chỉnh nội dung proposed action (ví dụ: sửa hạn mức tăng từ `50,000,000` xuống `20,000,000`), sau đó gọi `graph.update_state(config, {"proposed_action": new_action, "human_decision": "edit"})` $\rightarrow$ `graph.invoke(None, config)`.

### 3.4. Vị trí và Cơ chế lưu Audit Log
- **File lưu trữ:** [`audit_log.json`](file:///d:/HT/AI_Vinuni/Lab27/audit_log.json).
- **Cơ chế:** Append-only (đọc danh sách hiện tại $\rightarrow$ append bản ghi `AuditEntry` mới $\rightarrow$ ghi lại file JSON). Không bao giờ ghi đè làm mất lịch sử các quyết định trước đó.

---

## 🧠 4. Trả lời Câu hỏi Phản tư (Reflection Questions)

### 📌 Câu hỏi 1
> **Đề bài:** Ở Bước 4, chúng ta đã dùng `interrupt_before=["execute_high_risk_action"]`. Nếu mục tiêu của bạn là để con người rewrite một customer retention email vừa được generate trước khi nó di chuyển đến một routing node, bạn sẽ dùng `interrupt_before` hay `interrupt_after`? Tại sao?

**Trả lời:**
- **Lựa chọn:** Nên sử dụng **`interrupt_after=["generate_retention_email"]`** (hoặc `interrupt_before=["routing_node"]`).
- **Giải thích:**
  - Mục tiêu là con người cần xem và chỉnh sửa email **sau khi LLM đã tạo ra email đó**, nhưng **trước khi** email đó được chuyển sang node tiếp theo (routing node).
  - Khi thiết lập `interrupt_after=["generate_retention_email"]`, LangGraph sẽ chạy hoàn tất node sinh nội dung email và lưu vào `GraphState`, sau đó ngay lập tức tạm dừng graph. Lúc này, giao diện người dùng (UI) có thể hiển thị văn bản email đã tạo để con người đọc, chỉnh sửa trực tiếp, rồi dùng `graph.update_state(config, {"email_content": edited_text})` trước khi `invoke(None, config)` để tiếp tục luồng sang routing node.
  - Nếu dùng `interrupt_before=["generate_retention_email"]`, graph sẽ dừng lại khi email **chưa được tạo**, con người sẽ không có nội dung email nào do AI đề xuất để xem xét và rewrite.

---

### 📌 Câu hỏi 2
> **Đề bài:** Giả sử Streamlit UI của bạn hiện đang ép human phải review 500 actions `send_email` mỗi ngày vì confidence của agent bị kẹt ở `0.82` (ngay dưới threshold `0.85`). Hãy nêu các thay đổi cụ thể về UI/UX hoặc Architecture để ngăn chặn **Alert Fatigue** (Hội chứng mệt mỏi vì cảnh báo)?

**Trả lời:**

#### 1. Thay đổi về Kiến trúc (Architecture):
- **Tiered/Risk-Adjusted Confidence Thresholds (Phân tầng ngưỡng linh hoạt theo mức độ rủi ro):**
  - Không nên áp dụng một ngưỡng cứng 0.85 cho mọi loại hành động. Action gửi email giữ chân khách hàng vốn có rủi ro tài chính và pháp lý rất thấp, do đó có thể hạ threshold riêng cho `send_email` xuống **`0.80`** (trong khi vẫn giữ 0.85 hoặc 0.90 cho các hành động tài chính nhạy cảm).
- **Active Learning & Prompt/Model Calibration:**
  - Lưu lại các email có confidence 0.82 đã được human duyệt để đưa vào Few-shot Prompt hoặc fine-tune mô hình, giúp agent học được các trường hợp tương tự và nâng cao độ tự tin lên $> 0.85$.
- **Sampling / Quality Assurance Review (Kiểm tra theo tỷ lệ mẫu):**
  - Thay vì bắt buộc duyệt 100% (500/500 email), chỉ kích hoạt HITL ngẫu nhiên cho $10\% - 20\%$ số email trong dải $[0.80, 0.85]$ để kiểm soát chất lượng, phần còn lại cho phép tự động gửi nếu tuân thủ bộ quy tắc template an toàn.

#### 2. Thay đổi về Trải nghiệm Người dùng (UI/UX):
- **Batch Approval (Duyệt hàng loạt):**
  - Cung cấp giao diện bảng tổng hợp danh sách 500 email kèm checkbox "Select All" và nút "Approve Selected" để người vận hành có thể duyệt hàng loạt thay vì bấm từng cái một.
- **Smart Diff & Anomaly Highlighting:**
  - UI chỉ highlight các từ khóa nhạy cảm, số liệu tiền tệ hoặc điểm bất thường trong email thay vì bắt người duyệt phải đọc toàn bộ nội dung dài của 500 email.
- **Auto-Approval with Timed SLA (Tự động duyệt sau thời gian chờ):**
  - Nếu email rủi ro thấp không có phản hồi từ chối của human trong vòng $X$ giờ làm việc, hệ thống tự động giải phóng và gửi đi.

---

### 📌 Câu hỏi 3
> **Đề bài:** Bạn nhận thấy agent thường xuyên tự báo confidence là `0.95` khi đề xuất `increase_credit_limit`, nhưng nó lại thường xuyên sai về thu nhập thực tế của khách hàng. Tại sao việc chỉ phụ thuộc vào sự tự đánh giá confidence của LLM lại nguy hiểm? Và làm thế nào bạn có thể calibrate điểm số này trước bước routing?

**Trả lời:**

#### 1. Tại sao phụ thuộc hoàn toàn vào self-reported confidence của LLM lại nguy hiểm?
- **Hiện tượng Overconfidence & Hallucination (Tự tin thái quá và ảo giác):**
  - Điểm confidence mà LLM sinh ra trong câu trả lời (như `"confidence_score": 0.95`) thực chất chỉ là các token ngôn ngữ được dự đoán dựa trên xác suất từ ngữ trong ngữ cảnh prompt, chứ **không phải** là một ước lượng thống kê có căn cứ toán học về tính chính xác của dữ kiện.
  - LLM thường có xu hướng "tự tin cao" ngay cả khi thông tin nó trích xuất hoặc suy diễn bị sai lệch nghiêm trọng (hallucinated data về thu nhập).
- **Thiếu khả năng tự kiểm chứng sự thật (Fact-checking Gap):**
  - LLM không có khả năng tự tra cứu cơ sở dữ liệu gốc để xác minh con số thu nhập nếu không có các công cụ kiểm toán logic độc lập bên ngoài.

#### 2. Giải pháp Calibrate điểm số trước bước routing:
- **Deterministic Rule-based Verification (Xác thực bằng luật cứng Python):**
  - Trước khi routing, chạy một hàm validation kiểm tra chéo thu nhập do agent trích xuất với dữ liệu gốc trong Core Banking/Database. Nếu phát hiện sai lệch quá $\pm 5\%$, tự động giảm điểm `confidence_score` về $0.0$ hoặc trừ $0.5$ điểm.
- **Statistical Calibration (Hiệu chuẩn thống kê):**
  - Sử dụng các kỹ thuật như **Platt Scaling**, **Isotonic Regression** hoặc **Temperature Scaling** trên tập dữ liệu kiểm thử (validation set) để ánh xạ điểm tự đánh giá của LLM về đúng tần suất chính xác thực tế.
- **Log-probability / Perplexity Analysis:**
  - Đo lường log-probability của các token quan trọng (như con số thu nhập và tên hành động) từ API của LLM (nếu hỗ trợ) hoặc đo độ entropy đầu ra thay vì lấy chuỗi text số do prompt sinh ra.
- **Dual-Agent / Critic Architecture (Mô hình Giám sát phản biện):**
  - Bổ sung một node độc lập (`Validator/Critic Agent`) kiểm toán lại tính logic và tính toán số học giữa TOI, churn probability và hạn mức tín dụng trước khi chốt điểm confidence cuối cùng.
- **Hard Policy Guardrails:**
  - Duy trì triệt để Hard Policy Rule: Các hành động tài chính trọng yếu (`increase_credit_limit`) **luôn luôn** phải qua Human-in-the-Loop, tuyệt đối không bao giờ để điểm số tự phong của LLM vượt quyền chính sách an toàn.
