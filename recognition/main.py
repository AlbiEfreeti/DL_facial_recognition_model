import cv2
import time

from detector import FaceDetector

def main():

    detector = FaceDetector()

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
    
    prev_time = time.time()

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        faces = detector.detect(frame)

        for face in faces:

            box = face.bbox.astype(int)
            x1, y1, x2, y2 = box

            confidence = face.det_score

            cv2.rectangle(
                frame, 
                (x1, y1), 
                (x2, y2), 
                (0, 255, 0), 
                2
            )

            cv2.putText(
                frame,
                f"Confidence: {confidence:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        current = time.time()

        fps = 1 / (current - prev_time)

        prev_time = current

        cv2.putText(
            frame,
            f"FPS: {fps:.2f}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0,0,255),
            2,
        )

        cv2.imshow("Face Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
            