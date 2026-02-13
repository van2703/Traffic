from ultralytics import YOLO
def main():
    model = YOLO('D:/Workspace/b2/Intro_to_AI/Traffic/traffic_ai/yolo_cpu_train2/weights/best1.pt')   
    model.train(
        data='data.yaml',    
        epochs=40,
        imgsz=416,  
        device='cpu', 
        workers=2, 
        batch=4,       
        project='traffic_ai', 
        name='yolo_cpu_train'
    )
if __name__ == '__main__':
    main()