# 012 — Thực hành với con diều

## A. Chuẩn bị Raspberry Pi

Bạn cần có mã nguồn C++ của NanoInference, kèm các script và bộ kiểm thử. Bài này cung cấp [kite.sh](kite.sh) và [bảng số đo cũ trên Pi](zero-2-w.tsv). Chương trình và trọng số được lấy riêng. Bảng chép lại một lần đo trước đây, dùng dấu chấm thập phân và đơn vị mili giây. Chưa có Pi, bạn vẫn kiểm tra được phép tính ở mục 6.

### A.1 Trên máy phát triển

Dùng Raspberry Pi Imager cài Raspberry Pi OS Lite 64-bit. Đặt tên tài khoản, cấu hình Wi-Fi, bật SSH rồi khởi động Pi. Trên máy phát triển, mở terminal ở thư mục mã nguồn NanoInference có file `CMakeLists.txt`. Thay tài khoản, tên máy và chọn thư mục mới trên Pi của bạn.

```sh
pi=user@raspberrypi.local
git rev-parse HEAD
git status --short .
tar -cf - CMakeLists.txt include src scripts tests LICENSE |
  ssh "$pi" 'mkdir nano-kite && tar -xf - -C nano-kite'
ssh "$pi"
```

Ghi lại phiên bản mã nguồn và những thay đổi trên máy. Nếu dùng bản phát hành không kèm Git, ghi lại tên phiên bản và bỏ hai lệnh Git. Lệnh gửi file chép mã nguồn hiện có, để lại bản đã biên dịch và các mô hình đã tải trên máy phát triển.

### A.2 Trên Pi

Chạy lần lượt từng bước. Nếu có lỗi thì dừng để kiểm tra. Lưu phiên bản hệ điều hành và trình biên dịch cùng với kết quả đo.

```sh
cd ~/nano-kite
sudo apt update
sudo apt install build-essential cmake curl procps
uname -m
cat /etc/os-release
cmake --version
c++ --version
```

Kiểm tra kiến trúc là `aarch64`, CMake từ 3.20 trở lên. Biên dịch từng việc một cho đỡ tốn RAM. NEON cho phép bộ xử lý Arm làm phép tính trên nhiều số cùng lúc.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNANOLLM_NEON=ON
cmake --build build --parallel 1
ctest --test-dir build --output-on-failure
cmake --build build --target download-smollm2-Q4_K_M
model=models/SmolLM2-135M-Instruct-Q4_K_M.gguf
./build/nano-inference "$model" --ctx-size 512 --info
```

## B. Kiểm tra và đo

Khi tải, chương trình đối chiếu mã SHA-256 để kiểm tra file. Tìm ba dòng `model_quantization=Q4_K_M`, `runtime_context=512` và `packed_kernel=aarch64-neon`. Bộ kiểm thử mặc định kiểm tra từng thành phần. Muốn chạy thêm bộ kiểm thử tích hợp thì cần cả Q4_K_M lẫn Q8_0. Làm tiếp mục 4 và 5 ở cửa sổ Pi này.

### B.1 Theo dõi Pi

Mở thêm hai kết nối SSH tới Pi. Mỗi cửa sổ chạy một lệnh. Ghi lại bộ nguồn, cách tản nhiệt, nhiệt độ, xung nhịp và các cờ trạng thái trước, trong và sau khi đo.

```sh
watch -n 2 'vcgencmd measure_temp
vcgencmd measure_clock arm
vcgencmd get_throttled'
```

```sh
vmstat 1
```

Bit `0x4` cho biết máy đang bị giới hạn hiệu năng, còn `0x40000` cho biết máy từng bị giới hạn. Bỏ qua dòng số liệu đầu tiên của `vmstat`. Nếu `si` hoặc `so` liên tục khác 0 thì có dữ liệu chuyển qua lại với swap. Đo xong nhấn Ctrl+C ở hai cửa sổ này.

### B.2 So truyện rồi đo tốc độ

Từ thư mục chứa hướng dẫn này trên máy phát triển, chép script qua Pi. Nhớ thay tài khoản và tên máy.

```sh
scp kite.sh user@raspberrypi.local:~/nano-kite/
```

Quay lại cửa sổ Pi ban đầu và chạy lệnh sau.

```sh
sh kite.sh
```

Mỗi lần chạy tạo một thư mục `kite-results.*` mới. Ba bản truyện để đối chiếu nằm trong `1.txt`, `2.txt` và `4.txt`. Nếu truyện khác nhau hoặc máy không viết được token nào, script sẽ dừng. Nếu giống nhau, đọc thử xem truyện có theo đúng đề bài không.

Với mỗi số luồng, script đo tốc độ chạy làm nóng một lần rồi đo năm lần. Năm lượt này chỉ lưu số đo. Kiểm tra `prompt_tokens`, `generated_tokens`, `decode_steps` và `stop` của cả năm lượt trong từng file log trước khi so trung vị. Giữ log kèm ghi chú về Pi. Nếu máy chậm dần, đổi thứ tự ở vòng lặp thứ hai trong `kite.sh` thành `4 2 1` rồi đo lại.
