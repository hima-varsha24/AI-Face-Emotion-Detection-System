import cv2
from deepface import DeepFace
import time

# Emotions to track
EMOTIONS = ["angry", "happy", "sad", "surprise", "neutral"]

# Colors (BGR)
WHITE = (255, 255, 255)
NEON_PINK = (255, 0, 255)
GRAY = (180, 180, 180)

# Analyze every N seconds
ANALYZE_EVERY = 0.6

# Webcam
cap = cv2.VideoCapture(0)

# Face Detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Variables
last_analysis_time = 0
emotion_scores = {e: 0 for e in EMOTIONS}
top_emotion = "neutral"
top_conf = 0

# FPS
prev_time = time.time()
fps = 0


def analyze_emotion(frame_bgr):
    global emotion_scores, top_emotion, top_conf

    result = DeepFace.analyze(
        frame_bgr,
        actions=["emotion"],
        enforce_detection=False,
        silent=True
    )

    emo_dict = result[0]["emotion"]

    for e in EMOTIONS:
        emotion_scores[e] = float(emo_dict.get(e, 0.0))

    top_emotion = max(EMOTIONS, key=lambda e: emotion_scores[e])
    top_conf = int(emotion_scores[top_emotion])


print("Starting AI Face Emotion HUD... Press Q to quit")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    h, w = frame.shape[:2]

    # FPS Calculation
    current_time = time.time()

    if current_time != prev_time:
        fps = 1 / (current_time - prev_time)

    prev_time = current_time

    # Emotion Analysis
    if time.time() - last_analysis_time > ANALYZE_EVERY:
        try:
            analyze_emotion(frame)
            last_analysis_time = time.time()
        except Exception:
            pass

    # Face Detection
    gray_img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray_img,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80)
    )

    # Draw face box
    for (x, y, fw, fh) in faces:

        cv2.rectangle(
            frame,
            (x, y),
            (x + fw, y + fh),
            WHITE,
            2
        )

        cv2.putText(
            frame,
            f"{top_emotion.upper()} ({top_conf}%)",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            WHITE,
            2
        )

    # Top HUD
    cv2.rectangle(frame, (0, 0), (w, 45), (0, 0, 0), -1)

    cv2.putText(
        frame,
        "AI FACE EMOTION HUD",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        NEON_PINK,
        2
    )

    # FPS Display
    cv2.putText(
        frame,
        f"FPS: {int(fps)}",
        (w - 120, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        WHITE,
        2
    )

    # Emotion Panel
    panel_x = 20
    panel_y = 90
    line_h = 30
    max_bar_w = 180

    cv2.putText(
        frame,
        "Emotion Confidence",
        (panel_x, panel_y - 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        WHITE,
        1
    )

    for i, emo in enumerate(EMOTIONS):

        y_off = panel_y + i * line_h

        score = emotion_scores[emo]

        bar_w = int((score / 100.0) * max_bar_w)

        # Emotion Name
        cv2.putText(
            frame,
            emo.capitalize(),
            (panel_x, y_off),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            WHITE,
            1
        )

        # Bar Background
        cv2.rectangle(
            frame,
            (panel_x + 100, y_off - 12),
            (panel_x + 100 + max_bar_w, y_off + 5),
            (50, 50, 50),
            -1
        )

        # Bar Fill
        cv2.rectangle(
            frame,
            (panel_x + 100, y_off - 12),
            (panel_x + 100 + bar_w, y_off + 5),
            NEON_PINK if emo == top_emotion else GRAY,
            -1
        )

        # Percentage
        cv2.putText(
            frame,
            f"{int(score)}%",
            (panel_x + 290, y_off),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            WHITE,
            1
        )

    # Bottom Status
    cv2.putText(
        frame,
        f"Current Emotion: {top_emotion.upper()}",
        (20, h - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        WHITE,
        1
    )

    cv2.putText(
        frame,
        "Press Q to Quit",
        (w - 180, h - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        WHITE,
        1
    )

    cv2.imshow("AI Face Emotion HUD", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()