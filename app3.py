from flask import Flask, render_template, Response
import cv2, threading, time, torch, numpy as np, os, tempfile, math, collections, uuid
from collections import deque
from ultralytics import YOLO
from gtts import gTTS
from playsound import playsound

app = Flask(__name__)

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# ---------------- TRAFFIC SIGN MODEL ----------------
TRAFFIC_MODEL_PATH = r"C:\Users\CRD\Desktop\final_project\YOLOv8_results\traffic_sign_yolov8_accuracy\weights\best.pt"
traffic_model = YOLO(TRAFFIC_MODEL_PATH)
traffic_model.to(device)
if device == 'cuda':
    traffic_model.model.half()

traffic_classes = [
    'Hazard', 'L', 'No Entry', 'R', 'turn', 'Speed Bump Ahead',
    'Speed Limit -100-', 'Speed Limit -60-', 'Speed Limit -70-',
    'Speed Limit -80-', 'Speed Limit 30', 'Stop', 'turn',
    'do_not_turn_r', 'green_traffic_light', 'red_traffic_light',
    'yellow_traffic_light', 'yield sign'
]

voice_messages = {
    'Hazard': "Hazard sign detected. Please be careful.",
    'L': "Left turn sign detected. Please slow down and turn left.",
    'No Entry': "No entry sign detected. Do not enter.",
    'R': "Right turn sign detected. Please slow down and turn right.",
    'turn': "Turn sign detected. Please slow down and follow the direction given on sign.",
    'Speed Bump Ahead': "Speed bump ahead sign detected. Please slow down your vehicle.",
    'Speed Limit -100-': "Speed limit 100 kilometers per hour sign detected. Please adjust your speed.",
    'Speed Limit -60-': "Speed limit 60 kilometers per hour sign detected. Please adjust your speed.",
    'Speed Limit -70-': "Speed limit 70 kilometers per hour sign detected. Please adjust your speed.",
    'Speed Limit -80-': "Speed limit 80 kilometers per hour sign detected. Please adjust your speed.",
    'Speed Limit 30': "Speed limit 30 kilometers per hour sign detected. Please adjust your speed.",
    'Stop': "Stop sign detected. Please stop your vehicle.",
    'do_not_turn_r': "Do not turn right sign detected. Please follow traffic rules.",
    'green_traffic_light': "Green traffic light detected. You may proceed.",
    'red_traffic_light': "Red traffic light detected. Please stop.",
    'yellow_traffic_light': "Yellow traffic light detected. Please slow down.",
    'yield sign': "Yield sign detected. Please give way to other vehicles."
}

# ---------------- FLAGS ----------------
traffic_running = False
lane_running = False
frame_lock = threading.Lock()

# ---------------- LANE + COLLISION DETECTION ----------------
YOLO_LANE_MODEL = "yolov8s.pt"
CONF_THRESHOLD = 0.4
IOU_DIST = 80
IMMINENT_HEIGHT = 180
CAUTION_HEIGHT = 110
TARGET_CLASSES_LANE = {"car", "truck", "bus"}

class Tracker:
    def __init__(self):
        self.tracks = {}
    def update(self, detections, timestamp):
        assignments = []
        used_ids = set()
        for det in detections:
            cx, cy = det["centroid"]
            best_id = None
            best_dist = float("inf")
            for tid, info in self.tracks.items():
                if tid in used_ids:
                    continue
                px, py = info["centroid"]
                dist = math.hypot(cx - px, cy - py)
                if dist < best_dist:
                    best_dist = dist
                    best_id = tid
            if best_id and best_dist < IOU_DIST:
                info = self.tracks[best_id]
                info["centroid"] = det["centroid"]
                info["h_prev"] = info.get("h", det["h"])
                info["h"] = det["h"]
                info["last"] = timestamp
                info["history"].append((timestamp, det["h"]))
                while len(info["history"]) > 10:
                    info["history"].popleft()
                assignments.append((best_id, det))
                used_ids.add(best_id)
            else:
                tid = str(uuid.uuid4())[:8]
                self.tracks[tid] = {
                    "centroid": det["centroid"],
                    "h": det["h"],
                    "last": timestamp,
                    "history": collections.deque([(timestamp, det["h"])], maxlen=10),
                    "label": det["label"]
                }
                assignments.append((tid, det))
                used_ids.add(tid)
        for tid in list(self.tracks.keys()):
            if timestamp - self.tracks[tid]["last"] > 1.0:
                del self.tracks[tid]
        return assignments
    def get(self, tid):
        return self.tracks.get(tid, None)

def check_collision(track, frame_width):
    if not track: return "safe"
    h = track["h"]
    cx, _ = track["centroid"]
    if cx < frame_width * 0.3 or cx > frame_width * 0.7:
        return "safe"
    if len(track["history"]) >= 2:
        t0, h0 = track["history"][0]
        t1, h1 = track["history"][-1]
        rate = (h1 - h0) / max(1e-3, (t1 - t0))
    else:
        rate = 0
    if h > IMMINENT_HEIGHT or rate > 70:
        return "imminent"
    elif h > CAUTION_HEIGHT:
        return "caution"
    else:
        return "safe"

tracker = Tracker()
collision_model = YOLO(YOLO_LANE_MODEL)
collision_model.to(device)
if device == 'cuda':
    collision_model.model.half()
collision_names = collision_model.model.names

traffic_buffer = deque(maxlen=5)
last_announced_time = {}
COOLDOWN_SECONDS = 10
box_color = (0, 255, 0)

def speak(text):
    def _speak():
        try:
            tmp_path = os.path.join(tempfile.gettempdir(), f"voice_{int(time.time()*1000)}.mp3")
            gTTS(text=text, lang='en').save(tmp_path)
            playsound(tmp_path, block=False)
            time.sleep(3)
            os.remove(tmp_path)
        except Exception as e:
            print(f"Voice error: {e}")
    threading.Thread(target=_speak, daemon=True).start()

def generate_frames():
    global traffic_running, lane_running
    while traffic_running or lane_running:
        with frame_lock:
            ret, frame = cap.read()
        if not ret:
            continue

        display = frame.copy()

        # ---------------- Traffic Sign Detection ----------------
        if traffic_running:
            gray = cv2.cvtColor(display, cv2.COLOR_BGR2GRAY)
            mean_brightness = np.mean(gray)
            adjust_factor = np.clip(128 / (mean_brightness + 1e-5), 0.7, 1.3)
            display = cv2.convertScaleAbs(display, alpha=adjust_factor, beta=0)

            results = traffic_model.predict(display, imgsz=640, conf=0.45, iou=0.5, verbose=False, device=device)
            detections = []
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    detections.append((x1, y1, x2, y2, cls, conf))
            traffic_buffer.append(detections)

            smoothed = []
            all_dets = [d for det_list in traffic_buffer for d in det_list]
            for cls_id in set(d[4] for d in all_dets):
                cls_boxes = [d for d in all_dets if d[4] == cls_id]
                if not cls_boxes:
                    continue
                xs1, ys1, xs2, ys2, confs = zip(*[(b[0], b[1], b[2], b[3], b[5]) for b in cls_boxes])
                weights = np.array(confs)
                weights /= (weights.sum() + 1e-6)
                x1 = int(np.dot(xs1, weights))
                y1 = int(np.dot(ys1, weights))
                x2 = int(np.dot(xs2, weights))
                y2 = int(np.dot(ys2, weights))
                conf_avg = np.mean(confs)
                count = sum(1 for det_list in traffic_buffer if any(d[4] == cls_id for d in det_list))
                if count >= len(traffic_buffer) // 2:
                    smoothed.append((x1, y1, x2, y2, cls_id, conf_avg))

            for (x1, y1, x2, y2, cls, conf) in smoothed:
                class_name = traffic_classes[cls] if cls < len(traffic_classes) else 'Unknown'
                label = f"{class_name} ({conf:.2f})"
                cv2.rectangle(display, (x1, y1), (x2, y2), box_color, 2)
                cv2.putText(display, label, (x1, max(30, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)
                now = time.time()
                last_time = last_announced_time.get(class_name, 0)
                if class_name in voice_messages and now - last_time > COOLDOWN_SECONDS:
                    speak(voice_messages[class_name])
                    last_announced_time[class_name] = now

        # ---------------- Lane + Collision Detection ----------------
        if lane_running:
            results = collision_model.predict(display, imgsz=640, conf=0.45, iou=0.5, verbose=False, device=device)
            detections = []
            for r in results:
                for box in r.boxes:
                    cls_name = collision_names[int(box.cls[0])]
                    if cls_name.lower() not in TARGET_CLASSES_LANE:
                        continue
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    detections.append({"bbox": (x1, y1, x2, y2), "centroid": (cx, cy), "h": y2 - y1, "label": cls_name})

            tracks = tracker.update(detections, time.time())
            for tid, det in tracks:
                x1, y1, x2, y2 = det["bbox"]
                info = tracker.get(tid)
                status = check_collision(info, display.shape[1])
                color = (0, 255, 0)
                if status == "caution":
                    color = (0, 255, 255)
                    cv2.putText(display, "Caution: Vehicle ahead", (x1, y1 - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                elif status == "imminent":
                    color = (0, 0, 255)
                    cv2.putText(display, "Slow down to avoid collision!", (x1, y1 - 30), cv2.FONT_HERSHEY_DUPLEX, 0.7, color, 2)
                cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                cv2.putText(display, det["label"], (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        ret, buffer = cv2.imencode('.jpg', display)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/start_traffic')
def start_traffic():
    global traffic_running
    traffic_running = True
    return "Traffic detection started!"

@app.route('/stop_traffic')
def stop_traffic():
    global traffic_running
    traffic_running = False
    return "Traffic detection stopped!"

@app.route('/start_lane')
def start_lane():
    global lane_running
    lane_running = True
    return "Lane + Collision detection started!"

@app.route('/stop_lane')
def stop_lane():
    global lane_running
    lane_running = False
    return "Lane + Collision detection stopped!"

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(debug=True)
