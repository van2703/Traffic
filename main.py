import cv2
from ultralytics import YOLO
import os

#SETUP
video_path = r"D:\Workspace\b2\Intro_to_AI\Traffic\vid8.mov"
model = YOLO('yolov8n.pt') 

if not os.path.exists(video_path):
    print("Lỗi: Không tìm thấy file video.")
    exit()

cap = cv2.VideoCapture(video_path)

#CHỌN VẠCH
points = []

def handle_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        print(f"Đã chọn điểm: {(x, y)}")
        cv2.circle(setup_frame, (x, y), 5, (0, 0, 255), -1)
        cv2.imshow("Chon vach dem (Bam 2 diem)", setup_frame)

ret, setup_frame = cap.read()
if not ret: exit()
setup_frame = cv2.resize(setup_frame, (1020, 500))

cv2.imshow("Chon vach dem (Bam 2 diem)", setup_frame)
cv2.setMouseCallback("Chon vach dem (Bam 2 diem)", handle_click)

while len(points) < 2:
    cv2.waitKey(10)

cv2.destroyWindow("Chon vach dem (Bam 2 diem)")

start_point = points[0]
end_point = points[1]
print(f"Đã chốt vạch: {start_point} đến {end_point}")

offset = 15
counter = 0

counted_ids = {}          
cooldown_frames = 50     
frame_idx = 0    

while cap.isOpened():
    success, frame = cap.read()
    
    if success:
        frame_idx += 1

        frame = cv2.resize(frame, (1020, 500))

        results = model.track(frame, persist=True, verbose=False)
        annotated_frame = results[0].plot()

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xywh.cpu()
            track_ids = results[0].boxes.id.int().cpu().tolist()

            for box, track_id in zip(boxes, track_ids):
                x, y, w, h = box
                cx, cy = int(x), int(y)

                cv2.circle(annotated_frame, (cx, cy), 4, (0, 0, 255), -1)
                x_min = min(start_point[0], end_point[0])
                x_max = max(start_point[0], end_point[0])
                
                if x_min < cx < x_max:
                    if (end_point[0] - start_point[0]) != 0:
                        slope = (end_point[1] - start_point[1]) / (end_point[0] - start_point[0])
                        target_y = start_point[1] + slope * (cx - start_point[0])
                    else:
                        target_y = start_point[1]

                    if (target_y - offset) < cy < (target_y + offset):
                        if track_id not in counted_ids:
                            counter += 1
                            counted_ids[track_id] = frame_idx
                            cv2.line(annotated_frame, start_point, end_point, (0, 255, 0), 3)

                        else:
                            if frame_idx - counted_ids[track_id] > cooldown_frames:
                                counter += 1
                                counted_ids[track_id] = frame_idx
                                cv2.line(annotated_frame, start_point, end_point, (0, 255, 0), 3)

        cv2.line(annotated_frame, start_point, end_point, (0, 0, 255), 3)
        cv2.putText(annotated_frame, f"Count: {counter}", (30, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        cv2.imshow("AI Traffic Counter", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        if cv2.getWindowProperty("AI Traffic Counter", cv2.WND_PROP_VISIBLE) < 1:
            break
    else:
        break

cap.release()
cv2.destroyAllWindows()