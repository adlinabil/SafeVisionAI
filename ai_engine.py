import cv2
import time
from ultralytics import YOLO

# Import DatabaseManager yang baru saja kita buat
from database import DatabaseManager

class APDDetector:
    def __init__(self, model_path="best.pt", conf_threshold=0.5):
        print("[INFO] Memuat model AI...")
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.violation_classes = ["no-helmet", "no-vest"]

    def process_frame(self, frame):
        results = self.model.predict(frame, conf=self.conf_threshold, verbose=False)
        detected_violations = []
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                class_name = self.model.names[cls_id]
                
                if class_name in self.violation_classes:
                    color = (0, 0, 255)  # Merah
                    detected_violations.append(class_name)
                else:
                    color = (0, 255, 0)  # Hijau
                    
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"{class_name} {conf:.2f}"
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
        unique_violations = list(set(detected_violations))
        return frame, unique_violations

# ==========================================
# BAGIAN TESTING UTAMA
# ==========================================
if __name__ == "__main__":
    detector = APDDetector(model_path="best.pt", conf_threshold=0.5)
    
    # 1. Inisialisasi Database
    db = DatabaseManager()
    
    # 2. Pengaturan Cooldown (Jeda waktu dalam detik)
    COOLDOWN_SECONDS = 5
    # Menyimpan catatan waktu kapan terakhir kali jenis pelanggaran difoto
    last_log_time = {"no-helmet": 0, "no-vest": 0}
    
    cap = cv2.VideoCapture(0)
    print("[INFO] Kamera aktif. Tekan 'q' untuk keluar.")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        processed_frame, violations = detector.process_frame(frame)
        
        # 3. Logika Database + Cooldown
        current_time = time.time()
        for violation in violations:
            # Cek apakah sudah lewat 5 detik sejak difoto terakhir kali
            if (current_time - last_log_time[violation]) > COOLDOWN_SECONDS:
                print(f"📸 MENYIMPAN BUKTI PELANGGARAN: {violation}")
                
                # Simpan foto dan catat di database
                db.log_violation(violation, processed_frame)
                
                # Update waktu foto terakhir
                last_log_time[violation] = current_time
        
        cv2.imshow("Test AI Engine (Tekan Q untuk keluar)", processed_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()