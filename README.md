# Xưởng truyện nhỏ trên Render

Gói này triển khai web và FastAPI trên Render Free. Lịch sử và bộ sưu tập được lưu vào Cloud Firestore. Qwen3 chạy trên máy khác có endpoint HTTPS mà Render truy cập được.

1. Trong Firebase project `kid-story-272c4`, vào **Authentication → Sign-in method → Google** và bật Google.
2. Trong **Project settings → General → Your apps**, thêm hoặc mở ứng dụng **Web**. Lấy `apiKey` và `appId` trong Firebase SDK config.
3. Trong Render, chọn **New → Blueprint**, repo riêng tư và nhánh `main`. Điền `FIREBASE_WEB_API_KEY`, `FIREBASE_WEB_APP_ID` và `STORY_ALLOWED_EMAILS`. Giữ các email của nhóm đã cấu hình trong `STORY_ALLOWED_EMAILS`, cách nhau bằng dấu phẩy, để nhóm tiếp tục mở dữ liệu cũ. Tài khoản Google khác có lịch sử và bộ sưu tập riêng theo Firebase UID.
4. Thêm tên miền Render của service, ví dụ `kids-story-web.onrender.com`, trong **Firebase → Authentication → Settings → Authorized domains**. Chỉ điền hostname.
5. Trong **Render → Environment → Secret Files**, thêm file `firebase-service-account.json` để FastAPI đọc và ghi Firestore. Giữ khóa ngoài Git và chat.
6. Nếu có máy chạy model, đặt `STORY_MODEL_URL` hoặc `STORY_SFT_MODEL_URL` thành endpoint HTTPS của nhóm. Có thể đặt thêm `STORY_MODEL_TOKEN` hoặc `STORY_SFT_MODEL_TOKEN` nếu endpoint yêu cầu bearer token. Khi chưa có địa chỉ model, trang báo rõ khi tạo truyện.

Nếu Blueprint đã được tạo trước đó, cập nhật các biến ở **Environment** của web service. Hãy thử đăng nhập bằng tài khoản nhóm và một tài khoản Google ngoài nhóm. Truyện cũ của nhóm chỉ hiện với tài khoản nhóm. Tài khoản ngoài nhóm chỉ xem truyện đã qua guard của chính họ.

[Google Sign-In trên Firebase](https://firebase.google.com/docs/auth/web/google-signin) · [Blueprint của Render](https://render.com/docs/blueprint-spec)
Trang **Tất cả truyện** có thể đọc khi chưa đăng nhập. Sau khi tác giả tạo truyện có guard `allow`, **Đăng hiện tên** hoặc **Đăng ẩn danh** công bố nội dung sau guard cùng tên hiển thị đã chọn. Lịch sử, bộ sưu tập và bản thảo vẫn dùng phiên Google. Truyện cũ chưa có ID tác giả không hiện nút đăng công khai.
