# Lab 27: Human-in-the-Loop (HITL) Customer Churn Risk Workflow với LangGraph và Streamlit

Dự án triển khai hệ thống Agentic AI đánh giá nguy cơ rời bỏ dịch vụ của khách hàng (Customer Churn Risk) áp dụng kiến trúc **Human-in-the-Loop (HITL)**, kết hợp **Agent Reasoning**, **Confidence Routing**, **Hard Policy Rules**, giao diện phê duyệt **Streamlit** và hệ thống truy vết **Audit Logging**.

---

## 📂 1. Cấu trúc Thư mục

```text
d:/HT/AI_Vinuni/Lab27/
├── app.py                # Giao diện Streamlit UI, Action Card, Approve/Reject/Edit và Resume Graph logic
├── graph.py              # Định nghĩa GraphState, Agent Nodes, Routing logic, MemorySaver và Compilation
├── models.py             # Schema Pydantic AuditEntry phục vụ lưu vết Audit Trail chuẩn mực
├── audit_log.json        # File JSON lưu trữ toàn bộ lịch sử quyết định (append-only logic)
├── test_workflow.py      # Bộ kiểm thử tự động toàn diện 7 kịch bản logic nghiệp vụ
├── requirements.txt      # Khai báo các thư viện phụ thuộc (langgraph, langchain, streamlit, pydantic)
└── README.md             # Tài liệu chi tiết kiến trúc, vận hành và phân tích Reflection Questions
```

---

## 🚀 2. Cài đặt và Khởi chạy

### 2.1. Cài đặt Dependencies
Cài đặt các gói thư viện cần thiết thông qua file `requirements.txt`:
```bash
pip install -r requirements.txt
```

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

## ⚙️ 3. Kiến trúc Workflow & Phân Luồng Quyết Định (Mental Model)

### 3.1. Sơ đồ Luồng Hoạt động Chuẩn (Workflow Architecture)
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
              ┌──────────────┴──────────────┐
              ▼                             ▼
   [ Hard Policy Override ]        [ Low-risk Action ]
  (increase_credit_limit?)                  │
              │                             ▼
              ├─► YES: Human Review   (confidence >= 0.85?)
              │                             │
              │                     ┌───────┴───────┐
              │                     ▼ (YES)         ▼ (NO: Escalation)
              │             [ Auto-Execute ]   [ Escalation Path ]
              │             (execute_low_risk)         │
              │                     │                  │
              └──────────────┬──────┴──────────────────┘
                             ▼
              [ execute_high_risk_action ]
                (INTERRUPT_BEFORE Gate)
                             │
                             ▼
                  [ Streamlit Review UI ]
                 (Approve / Reject / Edit)
                             │
                             ▼
                      [ Resume Graph ]
                             │
                             ▼
                  [ Execute / Abort Action ]
                             │
                             ▼
                      [ Audit Logging ]
                             │
                             ▼
                          [ END ]
```

### 3.2. Phân Luồng Tư Duy: `Auto-Execution Path` vs `Human-Review / Escalation Path`

Nguyên lý thiết kế cốt lõi của hệ thống tuân theo thứ tự ưu tiên:
$$\text{Risk Policy Override (Hard Rule)} \succ \text{Confidence Threshold}$$

1. **Rule 1 - Hard Policy Override (Ưu tiên cao nhất):**
   - Nếu `proposed_action` là hành động tài chính nhạy cảm (`increase_credit_limit`), workflow **bắt buộc chuyển vào Human-Review Path** (`execute_high_risk_action`), bất kể `confidence_score` của agent đạt bao nhiêu (kể cả 0.99). Điểm số tự tin của LLM tuyệt đối không được phép bypass chính sách an toàn.
2. **Rule 2 - Auto-Execution Path:**
   - Nếu hành động là rủi ro thấp (ví dụ `send_email`) **VÀ** `confidence_score >= 0.85`, workflow tự động thực thi tại node `execute_low_risk_action` và ghi nhận log với `decision: "auto_executed"`.
3. **Rule 3 - Escalation Path (Chuyển tiếp khi thiếu tin cậy):**
   - Nếu `confidence_score < 0.85` (ngay cả đối với hành động rủi ro thấp như `send_email`), workflow sẽ kích hoạt **Escalation Path** chuyển sang `execute_high_risk_action` để yêu cầu Human Review. *(Lưu ý: Escalation Path không đồng nghĩa bản chất action là high-risk, mà thể hiện sự không chắc chắn của mô hình cần con người thẩm định).*

### 3.3. Cơ chế Human-in-the-Loop & Node Execution Semantics
- **State Checkpointing & Interrupt Gate:**
  Workflow sử dụng `MemorySaver()` và compile với `interrupt_before=["execute_high_risk_action"]`.
  - Khi luồng đi vào nhánh Human Review, Graph sẽ **TẠM DỪNG ngay trước khi node `execute_high_risk_action` chạy**, bảo toàn toàn bộ `GraphState` trong bộ nhớ.
  - Node `execute_high_risk_action` thực chất đóng vai trò là **Execution/Abort Handler sau khi Human Review**: Khi operator đưa ra quyết định trên Streamlit và resume graph, node này mới chạy để thực thi hành động đã duyệt, hủy bỏ nếu bị reject, hoặc áp dụng các tham số đã edit.
- **Quy trình tương tác trên Streamlit:**
  - **Approve:** `graph.update_state(config, {"human_decision": "approve"})` $\rightarrow$ `graph.invoke(None, config)` $\rightarrow$ Thực thi action ban đầu.
  - **Reject:** `graph.update_state(config, {"human_decision": "reject"})` $\rightarrow$ `graph.invoke(None, config)` $\rightarrow$ Hủy bỏ action an toàn.
  - **Edit:** Cho phép chỉnh sửa tham số (ví dụ điều chỉnh hạn mức tín dụng hoặc nội dung email) $\rightarrow$ `graph.update_state(config, {"proposed_action": new_action, "human_decision": "edit"})` $\rightarrow$ `graph.invoke(None, config)` $\rightarrow$ Thực thi action đã hiệu chỉnh.

### 3.4. Hệ thống Lưu trữ Audit Log
- **Môi trường Lab:** Dữ liệu được lưu tại [`audit_log.json`](file:///d:/HT/AI_Vinuni/Lab27/audit_log.json) theo cơ chế logic append (đọc danh sách $\rightarrow$ append `AuditEntry` $\rightarrow$ ghi lại file) để đảm bảo không bị ghi đè mất lịch sử.
- **Môi trường Production:** Trong hệ thống thực tế, Audit Trail bắt buộc phải sử dụng các cơ chế lưu trữ bất biến (Immutable & Append-only) thực sự như **JSONL (JSON Lines streaming)**, **PostgreSQL Append-Only Tables**, hoặc **Event Streams (Apache Kafka / AWS QLDB)** để chống sửa đổi trái phép và chịu tải ghi liên tục.

---

## 🧠 4. Trả lời Chuyên sâu 3 Câu hỏi Phản tư (Reflection Questions)

### 📌 Câu hỏi 1
> **Đề bài:** Ở Bước 4, chúng ta đã dùng `interrupt_before=["execute_high_risk_action"]`. Nếu mục tiêu của bạn là để con người rewrite một customer retention email vừa được generate trước khi nó di chuyển đến một routing node, bạn sẽ dùng `interrupt_before` hay `interrupt_after`? Tại sao?

**Trả lời:**
- **Lựa chọn tối ưu nhất:** Sử dụng **`interrupt_after=["generate_retention_email"]`**.
- **Phân tích kỹ thuật:**
  1. **Đúng về mặt ngữ nghĩa (Semantic Alignment):** Yêu cầu là con người cần xem và viết lại (rewrite) bản thảo email **ngay sau khi LLM vừa tạo xong**, nhưng **trước khi** dữ liệu email đó chuyển sang bước tiếp theo (routing). Khi cấu hình `interrupt_after=["generate_retention_email"]`, LangGraph sẽ chạy hoàn tất node sinh email, cập nhật nội dung vào `GraphState`, rồi tạm dừng ngay tại điểm đó.
  2. **Trải nghiệm và Thao tác State:** Tại điểm dừng này, giao diện người dùng trích xuất bản nháp email từ state để human review và rewrite. Sau khi chỉnh sửa, ta gọi `graph.update_state(config, {"email_content": edited_text})` và `graph.invoke(None, config)` để tiếp tục luồng sang routing node với nội dung email đã được chuẩn hóa.
  3. **So sánh với `interrupt_before`:**
     - Nếu đặt `interrupt_before=["generate_retention_email"]` thì graph sẽ dừng khi **chưa có email nào được tạo**, human sẽ không có nội dung mẫu của LLM để rewrite.
     - Đặt `interrupt_before=["routing_node"]` về mặt hành vi kỹ thuật cũng đạt hiệu quả tương tự, tuy nhiên xét về tính module hóa và quản lý vòng đời node, việc khai báo `interrupt_after` trực tiếp tại node sinh nội dung sẽ thể hiện rõ ràng ý định *"kiểm duyệt sản phẩm đầu ra của node này"* hơn.

---

### 📌 Câu hỏi 2
> **Đề bài:** Giả sử Streamlit UI của bạn hiện đang ép human phải review 500 actions `send_email` mỗi ngày vì confidence của agent bị kẹt ở `0.82` (ngay dưới threshold `0.85`). Hãy nêu các thay đổi cụ thể về UI/UX hoặc Architecture để ngăn chặn **Alert Fatigue** (Hội chứng mệt mỏi vì cảnh báo)?

**Trả lời:**

#### 1. Thay đổi về Kiến trúc (Architecture):
- **Hiệu chuẩn Ngưỡng theo Rủi ro Nghiệp vụ (Calibrated, Risk-Adjusted Thresholds):**
  - *Lưu ý quan trọng:* Không được tùy tiện hạ threshold từ 0.85 xuống 0.80 chỉ để giảm áp lực cho operator nếu chưa có cơ sở đánh giá rủi ro.
  - *Giải pháp chuẩn:* Cần phân tích dữ liệu kiểm thử thực nghiệm (Historical Validation Data) và mức độ tổn thất nghiệp vụ. Với action gửi email chăm sóc khách hàng (vốn có rủi ro tài chính/pháp lý thấp hơn rất nhiều so với tăng hạn mức tín dụng), nếu dữ liệu lịch sử chứng minh rằng ở mức confidence 0.80–0.84 chất lượng email vẫn đạt yêu cầu an toàn, chính sách rủi ro (Risk Policy) có thể chính thức phân bổ một ngưỡng riêng cho `send_email` (ví dụ `0.80`) thay vì dùng chung ngưỡng `0.85` của toàn hệ thống.
- **Kiểm soát Chất lượng theo Tỷ lệ Mẫu (Statistical QA Sampling):**
  - Thay vì duyệt 100% (500/500 email), áp dụng cơ chế tự động gửi cho các email sử dụng template chuẩn và chỉ lấy mẫu ngẫu nhiên $10\% - 20\%$ số email trong dải $[0.80, 0.85]$ để con người audit định kỳ.
- **Active Learning & Feedback Loop:**
  - Thu thập các quyết định Approve/Edit của con người đối với các email 0.82 để cập nhật Few-shot Examples hoặc fine-tune lại prompt/model. Điều này giúp agent học được các trường hợp biên (edge cases) và nâng cao confidence thực tế lên trên 0.85.

#### 2. Thay đổi về Trải nghiệm Người dùng (UI/UX):
- **Batch Approval (Duyệt hàng loạt theo lô):**
  - Nhóm các email có cùng đặc trưng phân khúc khách hàng vào một danh sách, cung cấp tính năng "Select All" và "Approve Batch" giúp xử lý hàng chục email cùng lúc thay vì bấm từng lượt riêng lẻ.
- **Smart Diff & Anomaly Highlighting (Làm nổi bật điểm dị thường):**
  - UI chỉ highlight các từ ngữ nhạy cảm, tên riêng hoặc điều khoản ưu đãi đặc biệt cần chú ý thay vì bắt người duyệt phải đọc toàn văn từng bức thư.
- **Auto-Approval with Timed SLA (Tự động thông qua sau thời hạn chờ):**
  - Đối với các tác vụ rủi ro cực thấp, nếu sau một khoảng thời gian SLA nhất định (ví dụ 4 giờ) mà human operator không có thao tác Reject/Edit, hệ thống được phép tự động giải phóng email.

---

### 📌 Câu hỏi 3
> **Đề bài:** Bạn nhận thấy agent thường xuyên tự báo confidence là `0.95` khi đề xuất `increase_credit_limit`, nhưng nó lại thường xuyên sai về thu nhập thực tế của khách hàng. Tại sao việc chỉ phụ thuộc vào sự tự đánh giá confidence của LLM lại nguy hiểm? Và làm thế nào bạn có thể calibrate điểm số này trước bước routing?

**Trả lời:**

#### 1. Tại sao phụ thuộc hoàn toàn vào self-reported confidence của LLM lại nguy hiểm?
- **Ảo giác và Tự tin thái quá (Overconfidence & Hallucination):**
  - Con số `"confidence": 0.95` mà LLM sinh ra trong chuỗi văn bản thực chất chỉ là việc dự đoán token từ ngữ tiếp theo dựa trên xác suất ngữ pháp/ngữ cảnh prompt, hoàn toàn **không phản ánh xác suất thống kê thực tế** về tính đúng đắn của dữ liệu.
  - LLM thường biểu hiện mức độ tự tin cực cao ngay cả khi thông tin nó trích xuất hoặc suy diễn toán học (như thu nhập khách hàng TOI) bị sai lệch hoàn toàn so với thực tế.
- **Khoảng trống xác thực thực tế (Lack of Grounded Fact-Checking):**
  - LLM bản chất là mô hình ngôn ngữ phi xác thực (non-deterministic reasoning engine), không có kết nối cơ sở dữ liệu thời gian thực để kiểm chứng tính toàn vẹn của hồ sơ tài chính nếu không có các lớp kiểm toán logic bên ngoài.

#### 2. Phương pháp Calibrate điểm số trước bước routing:
- **Kiểm tra Chéo Logic Cứng (Deterministic Database Cross-Validation):**
  - Trước khi đưa vào hàm routing, chạy một validation step bằng code Python thuần để đối chiếu thu nhập do LLM trích xuất với dữ liệu bảng lương/Core Banking gốc. Nếu độ lệch vượt quá ngưỡng cho phép (ví dụ $> 5\%$), tự động cưỡng chế hạ `confidence_score = 0.0`.
- **Hiệu chuẩn Thống kê Xác suất (Statistical Probability Calibration):**
  - Đo lường log-probability / softmax entropy của các token quan trọng từ API của mô hình (thay vì đọc chuỗi text tự phong `"confidence": 0.95`).
  - *Lưu ý quan trọng:* Bản thân raw log-probability cũng chưa phải là xác suất chuẩn. Ta cần áp dụng thêm các phương pháp hiệu chuẩn như **Platt Scaling**, **Isotonic Regression**, hoặc **Temperature Scaling** trên một tập kiểm thử độc lập (Held-out Validation Set) để ánh xạ điểm số đầu ra của mô hình về đúng tần suất chính xác thực tế.
- **Kiến trúc Phản biện Độc lập (Critic/Auditor Agent):**
  - Sử dụng một agent độc lập (chuyên trách thẩm định logic tài chính) để kiểm tra chéo tính hợp lý giữa TOI, Churn Probability và hạn mức tín dụng đề xuất trước khi tính toán confidence tổng hợp.
- **Hard Policy Guardrails (Chốt chặn chính sách bất biến):**
  - Luôn duy trì nguyên tắc: Các hành động tài chính nhạy cảm như `increase_credit_limit` **luôn luôn bắt buộc qua Human Review**, tuyệt đối không bao giờ cho phép điểm confidence (dù đã hiệu chuẩn) vượt quyền can thiệp của con người.
