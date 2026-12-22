import cv2

for camera_id in [0, 1]:
    print(f"Testing camera /dev/video{camera_id}...")

    cap = cv2.VideoCapture(camera_id)

    if not cap.isOpened():
        print("Could not open this camera.")
        continue

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    ret, frame = cap.read()

    if ret:
        print(f"Camera {camera_id} is working!")
        cv2.imshow(f"Camera {camera_id} - Press Q to close", frame)
        cv2.waitKey(0)
    else:
        print(f"Camera {camera_id} opened but no image received.")

    cap.release()
    cv2.destroyAllWindows()

print("Camera test finished.")
