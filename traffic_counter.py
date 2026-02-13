import cv2
from ultralytics import YOLO
import os

#SETUP
video_path = r"D:\Workspace\b2\Intro_to_AI\Traffic\vid_test\vid8.mov"
model = YOLO("best2.pt")

if not os.path.exists(video_path):
    print("Lỗi: Không tìm thấy file video.")
    exit()
cap = cv2.VideoCapture(video_path)

#CHỌN VẠCH BẰNG CHUỘT

points = []
def handle_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
        points.append((x, y))
        print(f"Đã chọn điểm: {(x, y)}")
        cv2.circle(setup_frame, (x, y), 5, (0, 0, 255), -1)
        cv2.imshow("Chon vach dem", setup_frame)

ret, setup_frame = cap.read()
if not ret:
    print("Không đọc được frame đầu tiên.")
    exit()

setup_frame = cv2.resize(setup_frame, (1020, 500))
cv2.imshow("Chon vach dem", setup_frame)
cv2.setMouseCallback("Chon vach dem", handle_click)

while len(points) < 2:
    cv2.waitKey(10)

cv2.destroyWindow("Chon vach dem")

start_point, end_point = points
print(f"--- Đã chốt vạch: {start_point} → {end_point} ---")
print("--- Đang chạy video... ---")

#BIẾN ĐẾM & LƯU TRẠNG THÁI
counter = 0
prev_positions = {}   # track_id -> (cx, cy)
counted_ids = set()   # ID đã đếm

#HÀM HÌNH HỌC
def side_of_line(p, a, b):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

#VÒNG LẶP CHÍNH
while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.resize(frame, (1020, 500))

    # YOLO detect + track
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        verbose=False,
        conf=0.4
    )

    annotated_frame = results[0].plot()

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu()
        track_ids = results[0].boxes.id.int().cpu().tolist()

        for box, track_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = map(int, box)
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            # vẽ tâm object
            cv2.circle(annotated_frame, (cx, cy), 4, (0, 0, 255), -1)

            if track_id in prev_positions and track_id not in counted_ids:
                prev = prev_positions[track_id]

                s1 = side_of_line(prev, start_point, end_point)
                s2 = side_of_line((cx, cy), start_point, end_point)

                # CẮT VẠCH
                if s1 * s2 < 0:
                    counter += 1
                    counted_ids.add(track_id)
                    cv2.line(annotated_frame, start_point, end_point, (0, 255, 0), 3)

            prev_positions[track_id] = (cx, cy)

    #HIỂN THỊ OUTPUT
    cv2.line(annotated_frame, start_point, end_point, (0, 0, 255), 3)

    cv2.putText(
        annotated_frame,
        f"Count: {counter}",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (255, 255, 255),
        3
    )

    cv2.imshow("AI Traffic Counter", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
    if cv2.getWindowProperty("AI Traffic Counter", cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
print(f"Final count = {counter}")
cv2.destroyAllWindows()