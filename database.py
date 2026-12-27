import sqlite3
from datetime import datetime
import os
import cv2

class DatabaseManager:
    def __init__(self, db_name="ppe_log.db", evidence_dir="evidence"):
        self.db_name = db_name
        self.evidence_dir = evidence_dir
        
        # Otomatis membuat folder 'evidence' jika belum ada
        if not os.path.exists(self.evidence_dir):
            os.makedirs(self.evidence_dir)
            
        self.init_db()

    def init_db(self):
        """Membuat tabel database jika belum ada."""
        conn = sqlite3.connect(self.db_name)
        cursor = conn.cursor()
        # Membuat tabel violations
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS violations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                violation_type TEXT,
                image_path TEXT
            )
        ''')
        conn.commit()
        conn.close()
        print("[INFO] Database SQLite siap beroperasi.")

    def log_violation(self, violation_type, frame):
        """Menyimpan foto pelanggaran dan mencatatnya ke database."""
        now = datetime.now()
        timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
        
        # Membuat nama file unik berdasarkan waktu (misal: 20261122_153022_no-vest.jpg)
        filename = now.strftime("%Y%m%d_%H%M%S") + f"_{violation_type}.jpg"
        image_path = os.path.join(self.evidence_dir, filename)
        
        # Simpan gambar ke folder evidence
        cv2.imwrite(image_path, frame)
        
        # Masukkan data ke SQLite
        conn = sqlite3.connect(self.db_name)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO violations (timestamp, violation_type, image_path)
            VALUES (?, ?, ?)
        ''', (timestamp, violation_type, image_path))
        conn.commit()
        conn.close()
        
        print(f"[DB] Bukti {violation_type} tersimpan di {image_path}")