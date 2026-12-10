import cv2


class PrivacyFilter:
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    def detect_faces(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
        )
        return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]

    def blur_faces(self, frame, faces=None):
        if faces is None:
            faces = self.detect_faces(frame)

        for (x, y, w, h) in faces:
            face_roi = frame[y:y + h, x:x + w]
            if face_roi.size == 0:
                continue

            kernel = max(15, (min(w, h) // 2) * 2 + 1)
            blurred = cv2.GaussianBlur(face_roi, (kernel, kernel), 0)
            frame[y:y + h, x:x + w] = blurred

        return frame, len(faces)
