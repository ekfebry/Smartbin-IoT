import cv2
import numpy as np
import paho.mqtt.client as mqtt
import json
import time
from datetime import datetime
try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

# ==========================================
# KONFIGURASI MQTT
# ==========================================
# Jika produksi, gunakan Mosquitto di VPS Anda sendiri
MQTT_BROKER = "broker.emqx.io" 
MQTT_PORT = 1883
MQTT_TOPIC = "smartbin/deposit"

# ==========================================
# KONFIGURASI MACHINE LEARNING
# ==========================================
MODEL_PATH = "model.tflite"
LABEL_PATH = "labels.txt"

# Inisialisasi Model TFLite
interpreter = Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
height = input_details[0]['shape'][1]
width = input_details[0]['shape'][2]

# Load Label
with open(LABEL_PATH, 'r') as f:
    # Mengambil teks label setelah angka index (jika ada)
    labels = []
    for line in f.readlines():
        parts = line.strip().split(' ', 1)
        if len(parts) > 1 and parts[0].isdigit():
            labels.append(parts[1])
        else:
            labels.append(parts[0])

# ==========================================
# FUNGSI LOGIKA POIN
# ==========================================
def calculate_points(label_name):
    """
    Logika konversi jenis botol ke poin berdasarkan labels.txt.
    """
    mapping = {
        "330ml": (10, "Botol Plastik Kecil"),
        "600ml": (15, "Botol Plastik Sedang"),
        "1500ml": (25, "Botol Plastik Besar")
    }
    
    label_lower = label_name.lower()
    for key, (pts, name) in mapping.items():
        if key.lower() in label_lower:
            return pts, name
            
    return 0, "Non-Botol / Tidak Dikenali"

# ==========================================
# INISIALISASI MQTT CLIENT
# ==========================================
# Inisialisasi MQTT CLIENT
# Gunakan CallbackAPIVersion.VERSION1 untuk kompatibilitas paho-mqtt 2.x
mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1)

def on_connect(client, userdata, flags, rc):
    if rc == 0:
        print("Terhubung ke MQTT Broker!")
    else:
        print(f"Gagal terhubung, kode: {rc}")

mqtt_client.on_connect = on_connect
mqtt_client.connect(MQTT_BROKER, MQTT_PORT, 60)
mqtt_client.loop_start()

# ==========================================
# MAIN LOOP (CAMERA & RECOGNITION)
# ==========================================
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Tidak dapat membuka kamera. Pastikan kamera terhubung.")
        return
        
    print("Sistem Smartbin Aktif. Siap mendeteksi...")

    # Simulasi User ID (Di lapangan ini didapat dari Scan QR di alat)
    current_user = "USER_EXAMPLE_123"

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Tampilkan instruksi di layar
        cv2.putText(frame, "Tekan 'S' untuk Buang Sampah", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        k = cv2.waitKey(1)
        
        # Simulasi pemicu (Trigger) - Bisa diganti sensor Proximity
        if k == ord('s'):
            print("Mendeteksi objek...")
            
            # 1. Pre-processing gambar untuk ML
            input_img = cv2.resize(frame, (width, height))
            input_img = np.expand_dims(input_img, axis=0).astype(np.float32)
            
            # Normalisasi jika model dilatih dengan normalisasi (0-1 atau -1 to 1)
            # input_img = (input_img - 127.5) / 127.5 

            # 2. Jalankan Inference
            interpreter.set_tensor(input_details[0]['index'], input_img)
            interpreter.invoke()
            
            # 3. Ambil Hasil
            output_data = interpreter.get_tensor(output_details[0]['index'])
            results = np.squeeze(output_data)
            top_index = np.argmax(results)
            confidence = results[top_index]
            
            label_detected = labels[top_index]

            # Ambang batas keyakinan (Confidence Threshold)
            if confidence > 0.7:
                points, bottle_name = calculate_points(label_detected)
                
                if points > 0:
                    # 4. Susun Payload Data
                    payload = {
                        "user_id": current_user,
                        "bottle_type": bottle_name,
                        "points": points,
                        "bin_id": "SB-MALANG-01",
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    }
                    
                    # 5. Kirim ke MQTT (Laravel akan mendengarkan ini)
                    mqtt_client.publish(MQTT_TOPIC, json.dumps(payload))
                    print(f"TERDETEKSI: {bottle_name} ({int(confidence*100)}%) -> {points} Poin Terkirim!")
                else:
                    print("Objek dikenali tapi tidak masuk kategori poin.")
            else:
                print("Objek tidak jelas, silakan coba lagi.")

        # Preview Kamera
        cv2.imshow("Smartbin IoT Terminal", frame)

        if k == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    mqtt_client.loop_stop()

if __name__ == "__main__":
    main()