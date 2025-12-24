import cv2
import json

roi = None
baseline_point = None
drawing = False
ix, iy = -1, -1
frame = None
captured = False


def mouse_callback(event, x, y, flags, param):
    global ix, iy, drawing, roi, baseline_point, frame

    if not captured:
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        if roi is None:
            drawing = True
            ix, iy = x, y
        else:
            if baseline_point is None:
                baseline_point = (x, y)
                print(f" Baseline selected at: {x}, {y}")

    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        temp = frame.copy()
        cv2.rectangle(temp, (ix, iy), (x, y), (255, 0, 0), 2)
        cv2.imshow("Calibration", temp)

    elif event == cv2.EVENT_LBUTTONUP and drawing:
        drawing = False
        roi = (min(ix, x), min(iy, y), max(ix, x), max(iy, y))
        print("ROI selected:", roi)


def main():
    global frame, captured

    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("❌ Camera not detected")
        return

    cv2.namedWindow("Calibration")
    cv2.setMouseCallback("Calibration", mouse_callback)

    print("\nINSTRUCTIONS:")
    print("▶ Press SPACE to capture frame")
    print("1️ Draw ROI (make it tall, extend below baseline)")
    print("2️ Click BASELINE point")
    print("3️ Press 'S' to save calibration\n")

    while True:
        if not captured:
            ret, live = cap.read()
            if not ret:
                break
            cv2.imshow("Calibration", live)
        else:
            display = frame.copy()

            if roi:
                cv2.rectangle(display, (roi[0], roi[1]),
                              (roi[2], roi[3]), (255, 0, 0), 2)

            if baseline_point:
                cv2.circle(display, baseline_point, 6, (0, 0, 255), -1)
                cv2.putText(display, "Baseline",
                            (baseline_point[0] + 5, baseline_point[1] - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 255, 0), 2)

            cv2.imshow("Calibration", display)

        key = cv2.waitKey(1) & 0xFF

        if key == 32 and not captured:
            frame = live.copy()
            captured = True
            print("📸 Frame captured")

        elif key == ord('s') and roi and baseline_point:
            baseline_value = float(input("Enter baseline water level (e.g. 8.0): "))
            baseline_unit = input("Enter unit (m / cm): ")
            scale_per_pixel = float(
                input("Enter real-world height per pixel (e.g. 0.01 for meters): ")
            )

            data = {
                "roi": roi,
                "baseline_y": baseline_point[1],
                "baseline_value": baseline_value,
                "baseline_unit": baseline_unit,
                "scale_per_pixel": scale_per_pixel
            }

            with open("calibration.json", "w") as f:
                json.dump(data, f, indent=4)

            print(" calibration.json saved successfully")
            break

        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
