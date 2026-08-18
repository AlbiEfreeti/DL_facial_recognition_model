import cv2
import time

from .detector import FaceDetector
from database.face_database import FaceDatabase

def main():

    detector = FaceDetector()
    database = FaceDatabase()

    cap = cv2.VideoCapture(0)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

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
                (203, 192, 255), 
                2
            )

            cv2.putText(
                frame,
                f"Confidence: {confidence:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (203, 192, 255),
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
            (203, 192, 255),
            2,
        )

        cv2.imshow("Face Detection", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('r'):
            if len(faces) != 1:
                print("Registration requires exactly one face.")

            else:

                name = input("Enter a persons name:")
                face = faces[0]
                embedding = face.embedding
                database.add_face(name, embedding)
                print(f"Registered {name}")    

        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
            