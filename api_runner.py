"""
api_runner.py (Yarışma Günü Sürümü - Saf Ağ Bağlantısı)
"""

import os
import json
import requests
import cv2
import numpy as np
from dotenv import load_dotenv
from ai_core import AIEngine

# Arkadaşının hazırladığı .env dosyasını çekiyoruz
load_dotenv()
SERVER_URL = os.getenv("EVALUATION_SERVER_URL")
USERNAME = os.getenv("TEAM_USERNAME")
PASSWORD = os.getenv("TEAM_PASSWORD")

def main():
    print("--- TEKNOFEST COMPETITION SYSTEM RUNNING ---")
    
    # Zeka motoru başlatılıyor
    ai = AIEngine(ref_image_path="ref_object.jpg")
    
    # Sunucudan veya jüriden alınacak aralıklar
    target_intervals = [(600, 1100), (2000, 3000), (6000, 7000), (7500, 8500)]
    
    max_frames = 2250
    frame_counter = 0

    while frame_counter < max_frames:
        try:
            # 1. SUNUCUDAN KAREYİ CANLI OLARAK ÇEK (Arkadaşının .env bilgileriyle)
            response = requests.get(f"{SERVER_URL}/api/get_next_frame", auth=(USERNAME, PASSWORD))
            
            if response.status_code != 200:
                continue
                
            # Gelen veriyi OpenCV formatına çevir
            image_array = np.asarray(bytearray(response.content), dtype=np.uint8)
            frame_bgr = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
            
            frame_counter += 1
            frame_id = f"frame_{str(frame_counter * 50).zfill(5)}.jpg" 

            # 2. OTONOM ARALIK KONTROLÜ
            is_in_interval = False
            for (start, end) in target_intervals:
                if start <= frame_counter * 50 <= end: # Jürinin frame_id mantığına göre burası uyarlanabilir
                    is_in_interval = True
                    break

            # 3. ZEKAYA GÖNDER VE JSON ÇIKTISINI AL
            result_json = ai.process_frame(frame_bgr, frame_id, is_in_interval, object_id=1)

            # 4. JSON PAKETİNİ SUNUCUYA POSTALA
            requests.post(f"{SERVER_URL}/api/submit", json=result_json, auth=(USERNAME, PASSWORD))
            print(f"[TO SERVER] {json.dumps(result_json)}")

        except Exception as e:
            print(f"[ERROR]: {e}")
            
if __name__ == "__main__":
    main()