import cv2
import numpy as np
import json

# ================= LOAD CALIBRATION ================= #

with open("calibration.json", "r") as f:
    calib = json.load(f)

X1_ROI, Y1_ROI, X2_ROI, Y2_ROI = calib["roi"]
BASELINE_Y = calib["baseline_y"]
BASELINE_VALUE = calib["baseline_value"]
SCALE_PER_PX = calib["scale_per_pixel"]
UNIT = calib["baseline_unit"]

# ================= CONFIG ================= #

EMA_ALPHA = 0.25
MAX_DISPLAY_HEIGHT = 800

# ======================================== #

def resize_frame(frame):
    h, w = frame.shape[:2]
    if h > MAX_DISPLAY_HEIGHT:
        scale = MAX_DISPLAY_HEIGHT / h
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
    return frame


def detect_waterline(gray, prev_y):
    roi = gray[Y1_ROI:Y2_ROI, X1_ROI:X2_ROI]

    grad = cv2.Sobel(roi, cv2.CV_64F, 0, 1, ksize=5)  # vertical gradient
    grad = np.abs(grad)

    row_strength = grad.mean(axis=1)
    row_strength = cv2.GaussianBlur(row_strength, (1, 15), 0)

    y_rel = int(np.argmax(row_strength))
    y = Y1_ROI + y_rel

    if prev_y is not None and abs(y - prev_y) > 40:
        return prev_y

    return y


def main():
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("❌ Camera not detected")
        return

    prev_y = None
    smooth_y = None

    print("✔ Real-time water level detection started")
    print("✔ Absolute measurement enabled")
    print("Press 'Q' to exit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = resize_frame(frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        y = detect_waterline(gray, prev_y)

        if smooth_y is None:
            smooth_y = y
        else:
            smooth_y = int(EMA_ALPHA * y + (1 - EMA_ALPHA) * smooth_y)

        prev_y = smooth_y

        # ================= REAL WATER LEVEL ================= #
        delta_real = (BASELINE_Y - smooth_y) * SCALE_PER_PX
        water_level = BASELINE_VALUE + delta_real

        display = frame.copy()

        # Waterline
        cv2.line(display, (0, smooth_y),
                 (display.shape[1], smooth_y), (0, 0, 255), 2)

        # Baseline
        cv2.line(display, (0, BASELINE_Y),
                 (display.shape[1], BASELINE_Y), (255, 255, 0), 2)

        # ROI
        cv2.rectangle(display,
                      (X1_ROI, Y1_ROI),
                      (X2_ROI, Y2_ROI),
                      (255, 0, 0), 1)

        cv2.putText(display,
                    f"Water Level: {water_level:.2f} {UNIT}",
                    (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (0, 255, 0), 3)

        cv2.imshow("Real-Time Water Level", display)

        if cv2.waitKey(1) & 0xFF in [ord('q'), ord('Q')]:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
