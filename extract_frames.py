import cv2
import os

video_path = "HoangQuocViet.movp"  
output_dir = "frames"        

os.makedirs(output_dir, exist_ok=True)

cap = cv2.VideoCapture(video_path)

fps = cap.get(cv2.CAP_PROP_FPS)
interval = int(fps * 2) 

count = 0
img_id = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if count % interval == 0:
        img_name = f"frame_{img_id}.jpg"
        cv2.imwrite(os.path.join(output_dir, img_name), frame)
        img_id += 1

    count += 1

cap.release()
print("Done!")
