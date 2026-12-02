# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Nguyễn Tài Minh Huy
- MSSV: 2A202603828
- Repo: https://github.com/ArthurTheMana/K5-L3B-Track3-Day18-NguyenTaiMinhHuy-2A202603828-MemorySystems4AgentTrack3-DAY18-MemorySystems4Agent
- Commit code đã chạy: c028122054d5aa51c596f83816fc0f0bacfa422b
- Môi trường: Windows, PowerShell trong VS Code, Python 3.13.17, pytest 8.4.2, môi trường `.venv`.
- Cài đặt: `python -m venv .venv`, `.\.venv\Scripts\Activate.ps1`, `python -m pip install -r lab/config/requirements.txt`. Live mode dùng thêm `python -m pip install -r lab/config/requirements-live.txt`.
- Kiểm tra: `python lab/tools/check_frozen.py`, `python lab/tools/test_lab.py -q`, `python lab/src/benchmark.py`. Live mode dùng `.env` riêng (không commit), provider OpenRouter, model `openai/gpt-4o-mini`, temperature 0.0 và `LAB_FORCE_OFFLINE=0`. Chạy `python lab/results/live_evaluation.py` để tái hiện demo; core tests và benchmark chạy offline.

## Thiết kế CP1–CP3

Baseline (`lab/src/agent_baseline.py`) giữ lịch sử theo thread trong RAM, không tạo User.md. Advanced (`lab/src/agent_advanced.py`) dùng ba lớp: lịch sử gần nhất, hồ sơ bền vững User.md theo user và summary của các tin nhắn cũ. `estimate_tokens()` trong `lab/src/memory_store.py` bỏ khoảng trắng hai đầu, trả 0 cho chuỗi rỗng và làm tròn lên số ký tự chia 4. Đây chỉ là ước lượng, không phải tokenizer thật.

`UserProfileStore` đọc/ghi UTF-8, sửa một lần xuất hiện, từ chối user ID không hợp lệ và kiểm tra đường dẫn sau resolve để tránh ghi ngoài root. `extract_profile_updates()` dùng quy tắc tiếng Việt, bỏ câu hỏi và yêu cầu recall, tách các trường ổn định. `_persist_profile_updates()` ghi hồ sơ Markdown theo field, thay fact cũ bằng fact mới và hợp nhất preference tương thích bằng `merge_response_style()`. Ví dụ địa điểm làm việc không được ghi đè nghề nghiệp. Các thread được tách theo thread ID; thiết kế giả định ID thread duy nhất, chưa kiểm chứng trường hợp hai user dùng cùng ID thread.

`CompactMemoryManager.append()` kiểm tra ngưỡng token, chuyển phần lịch sử cũ sang summary, giữ các tin nhắn gần nhất và đếm số lần compact. Facts được giữ riêng với ghi chú ngắn để hạn chế mất thông tin qua nhiều lần nén. Advanced đọc User.md, summary và recent messages khi tạo context; ưu tiên hồ sơ mới hơn lịch sử cũ. Việc nén và trích xuất hiện dùng heuristic, không phải tóm tắt ngữ nghĩa bằng LLM.

## Hai bảng benchmark CP4

Kết quả offline cuối cùng đã quan sát trên máy local, sau B3. Log: `lab/results/benchmark.txt`.

### Standard benchmark

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2795 | 12692 | 0.0000 | 1.00 | 0 | 0 |
| Advanced | 2867 | 19399 | 1.0000 | 5.00 | 429 | 0 |

### Long-context stress benchmark

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2569 | 21679 | 0.0000 | 1.00 | 0 | 0 |
| Advanced | 2675 | 8089 | 1.0000 | 5.00 | 338 | 10 |

`lab/src/benchmark.py`: recall chuẩn hóa Unicode NFC và casefold, đối chiếu chuỗi expected trong response; đủ facts = 1, một phần = 0.5, không có = 0. Quality = 0 nếu response rỗng, ngược lại 1 + 4 × recall. Lấy trung bình trên các câu recall. Quality phụ thuộc recall, không phải đánh giá ngữ nghĩa độc lập. Agent tokens cộng user và assistant mới; prompt tokens cộng context xử lý mỗi lượt (Advanced gồm hồ sơ, summary, recent); compactions cộng theo các thread training và recall. Memory growth là chênh lệch dung lượng trước/sau, gồm metadata decay ở Advanced. Mỗi agent/suite có thư mục tạm sạch; cùng dữ liệu, recall ngay sau từng conversation, mỗi câu recall một thread mới. Expected chỉ dùng ngoài agent để chấm. Hai lần chạy sau tích hợp B3 cho cùng các chỉ số trên (lần kiểm tra benchmark và lần lưu evidence).

## Phân tích và test CP5

Advanced đọc hồ sơ từ đĩa nên có thể recall sau khi tạo instance mới; Baseline không có bộ nhớ bền vững. Standard tốn thêm 6707 prompt tokens (52.85%) vì đưa hồ sơ vào context, không kích hoạt compact. Stress giảm 13590 prompt tokens (62.69%), từ 21679 xuống 8089, với 10 compactions. Đây là trade-off giữa khả năng ghi nhớ, dung lượng và chi phí context; token ước lượng không tương đương hóa đơn API.

Các vòng cải tiến: V1 Standard 92.86%, Stress 50%; V2 Standard 85.71%, Stress 100%; V3 cả hai đạt 100%. Diagnostics phát hiện câu hỏi về thú cưng ghi đè fact thành “con gì”, preference ví dụ ghi đè preference ngắn gọn, và cách hỏi “còn ở” chưa được nhận diện. Bản sửa chặn recall requests khi extract, hợp nhất preference và bổ sung từ khóa location. Trước đó cũng sửa việc nhận nhầm địa điểm làm việc thành nghề nghiệp và trích tên quá dài. Sau V3, 27/27 autograder PASS; sau B3, toàn bộ 60 tests PASS (lần lưu log 2.26s), 39/39 frozen files match. Kết quả benchmark được cải thiện trên chính dataset đã quan sát, nên không suy ra khả năng tổng quát 100%.

Bốn test bắt buộc trong `lab/tests/student/test_agents.py`: CRUD Markdown, kích hoạt compact, cross-session recall và so sánh prompt load trên thread dài. Sáu test ngoài dataset kiểm tra tách tên, không ghi đè nghề bởi địa điểm làm việc, merge preference, bảo vệ pet khi recall, cách hỏi location khác và giữ fact qua nhiều lần compact. Ba test bonus kiểm tra threshold, decay/restart/refresh và live routing bằng mock. Tổng 13 student tests; log `lab/results/pytest-core.txt`, `pytest-student.txt`, `pytest-full.txt`, `pytest-bonus.txt`, `frozen.txt`.

Giới hạn: regex không hiểu hết cách diễn đạt, summary có thể mất chi tiết, so khớp chuỗi có thể cho điểm dù câu trả lời chứa mâu thuẫn; chưa có đánh giá độc lập trên tập dữ liệu lớn. Không nên coi fact được lưu là chân lý chỉ vì nó truy xuất được.

## Bonus và tự đánh giá

**B1 — Confidence threshold:** `_profile_confidence()` cho 0.4 đối với dấu hiệu không chắc chắn, 0.9 mặc định; chỉ ghi persistent profile khi đạt ngưỡng cấu hình (0.7 trong lần chạy). `test_confidence_threshold_low_vs_high` so ngưỡng thấp/cao. Lợi ích: hạn chế ghi thông tin không chắc chắn; rủi ro: heuristic theo cả tin nhắn, không phải xác suất đã hiệu chuẩn, có thể bỏ fact đúng hoặc giữ fact sai; lịch sử thread vẫn có thể chứa dữ liệu chưa xác nhận.

**B2 — Memory decay:** `memory_confidence()` dùng C(t)=C0×0.5^(t/30) với t tính theo ngày, áp dụng location và profession; lưu timestamp và confidence trong decay.json, làm mới khi xác nhận. Không xóa fact mà yêu cầu xác nhận lại khi dưới ngưỡng. Test `test_memory_decay_restart_and_refresh` dùng đồng hồ giả lập, kiểm tra restart/refresh. Metadata tăng 124 bytes ở mỗi suite so với B1. Rủi ro: fact cũ vẫn có thể đúng, chu kỳ 30 ngày là lựa chọn heuristic.

**B3 — Live mode:** hai agent dùng `build_chat_model()` theo provider config; Advanced gửi hồ sơ đã xác nhận, summary và recent messages vào dynamic prompt, hạn chế đưa lịch sử cũ khi có stale fact. Offline vẫn hoạt động không cần key. Mock test `test_live_routing_and_memory` PASS. Demo thực tế qua OpenRouter đạt 4/4 PASS sau sửa encoding:

| Agent | Mode | Recall đúng tên và nghề | Memory bytes | Provider input tokens (training + recall) |
|---|---|---|---:|---:|
| Baseline | Offline | Không | 0 | N/A |
| Advanced | Offline | Có | 121 | N/A |
| Baseline | Live | Không | 0 | 99 |
| Advanced | Live | Có | 121 | 312 |

Tổng 411 input tokens thực tế ở lần demo; chưa ghi đủ output tokens nên không tính chính xác chi phí. Kết quả demo có thể thay đổi khi gọi LLM lại. Live có chi phí, độ trễ, lỗi mạng và rủi ro prompt injection/riêng tư; dùng dữ liệu giả lập, không ghi secret vào log. Đây là tích hợp chat model trực tiếp, không phải triển khai đầy đủ LangGraph tool-calling. Evidence cần lưu từ lần chạy thật: `lab/results/live-evaluation.txt`; script tái hiện `lab/results/live_evaluation.py`.

Tự đánh giá dự kiến (không phải điểm giảng viên):

| Tiêu chí | Tự đánh giá / tối đa | Căn cứ |
|---|---:|---|
| C1 | 5/5 | Estimator chung, CP1 tests |
| C2 | 10/10 | CRUD, path containment và user isolation tests |
| C3 | 15/15 | Compact/repeated compaction, giảm prompt stress |
| C4 | 10/10 | Baseline và counters |
| C5 | 15/15 | Persistent recall sau restart và context accounting |
| C6 | 10/10 | Correction, noise, isolation trong tests |
| C7 | 10/10 | Scoring và sáu chỉ số |
| C8 | 10/10 | Fresh threads, clean state, benchmark lặp lại |
| C9 | 5/5 | 4 test bắt buộc và 9 test bổ sung |
| C10 | 10/10 dự kiến | Báo cáo và evidence, cần kiểm tra đủ trước khi nộp |
| Tổng bắt buộc | 100/100 dự kiến | Chờ đọc code/vấn đáp/chấm chính thức |
| B1 | 3/3 dự kiến | Threshold test |
| B2 | 3/3 dự kiến | Decay/restart/refresh test |
| B3 | 4/4 dự kiến | Mock + real demo, cần log thật |
| Bonus | 10/10 dự kiến | Ghi riêng, không bù điểm bắt buộc |

Phần còn thiếu trước khi nộp: xác nhận commit cuối, log live, kiểm tra tên repo theo mẫu và rà soát báo cáo. Các hạn chế kỹ thuật nêu trên vẫn tồn tại; không tự suy từ test PASS ra điểm chính thức.

## AI, tài liệu tham khảo và khó khăn

Có sử dụng ChatGPT để giải thích yêu cầu, đề xuất và tạo code cho CP1–CP5, bonus, regression tests, script diagnostics và bản nháp báo cáo. Em chạy code, đọc traceback, cung cấp kết quả thực tế, thay file và kiểm tra lại bằng autograder, student tests, frozen checker, benchmark và demo API. Cần tự rà soát và hiểu code trước khi nộp/vấn đáp.

Khó khăn: PowerShell chặn activate.ps1; dùng ExecutionPolicy RemoteSigned phạm vi Process. Hai file tải trùng tên khiến copy nhầm bản B1; kiểm tra tên và thời gian sửa rồi import đúng. Khi pipe tiếng Việt vào Python, lần demo đầu không extract được fact; đặt OutputEncoding, Console.OutputEncoding và PYTHONIOENCODING thành UTF-8, kiểm tra extraction rồi chạy lại đạt 4/4. Quyết định thiết kế quan trọng: giữ offline để tái lập, tách estimated token khỏi provider input token, không hardcode expected facts, giữ nguyên frozen files.

Nguồn: tài liệu đề bài `docs/CHECKPOINTS.md`, `docs/contracts.md`, `docs/RUBRIC.md`, `docs/SUBMISSION.md`; repo gốc https://github.com/VinUni-AI20k/K5-L34-Track3-DAY18-MemorySystems4Agent ; OpenRouter https://openrouter.ai/docs ; Python tempfile https://docs.python.org/3/library/tempfile.html ; pytest https://docs.pytest.org/ ; PowerShell execution policy https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.core/about/about_execution_policies .

