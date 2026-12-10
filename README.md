# Xưởng truyện nhỏ trên Render

Gói này triển khai giao diện và FastAPI trên một Render Web Service. Gói dùng Cloud Firestore cho lịch sử và bộ sưu tập. Qwen3 cần chạy ở một máy có đủ RAM và có endpoint mà Render truy cập được.

1. Đưa mã nguồn của thư mục này lên một repo Git riêng tư. Trong Render, chọn **New → Blueprint** và kết nối repo đó để dùng `render.yaml`.
2. Điền hai tên đăng nhập khác nhau và hai mật khẩu, mỗi mật khẩu tối thiểu 16 ký tự. Chọn gói **Free** để thử web và API.
3. Trong **Environment → Secret Files**, thêm `firebase-service-account.json`. Render sẽ đặt file tại `/etc/secrets/firebase-service-account.json`. Giữ khóa ngoài Git.
4. Khi có máy chạy Qwen3, đặt `STORY_MODEL_URL` và/hoặc `STORY_SFT_MODEL_URL` theo endpoint HTTPS. Địa chỉ loopback trên laptop không truy cập được từ Render. Các endpoint Qwen3 phải do nhóm kiểm soát và giới hạn truy cập. Nếu endpoint dùng bearer token, cấu hình `STORY_MODEL_TOKEN` hoặc `STORY_SFT_MODEL_TOKEN` bằng biến môi trường bí mật.
5. Mở URL Render, đăng nhập và thử xem lịch sử. Thử tạo truyện sau khi đã có endpoint model cho chế độ được chọn. Khi chưa có endpoint, web sẽ báo rõ thay vì gọi một cổng trên máy Render.

[Blueprint của Render](https://render.com/docs/blueprint-spec)
