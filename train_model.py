from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('yolov8n.pt')
    print("[INFO] Memulai proses training menggunakan CPU...")

    results = model.train(
        data='APD.v2i.yolov8/data.yaml',
        epochs=25,
        imgsz=640,
        batch=8,
        device='cpu',
        plots=True
    )