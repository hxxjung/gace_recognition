import cv2
import face_recognition

# -------------------------------------
# 1. 사전에 등록된 얼굴 불러오기
# -------------------------------------
known_face_encodings = []
known_face_names = []

# 예시: 사진 파일에서 얼굴 인코딩 생성
def register_face(image_path, name):
    img = face_recognition.load_image_file(image_path)
    encodings = face_recognition.face_encodings(img)
    if len(encodings) > 0:
        known_face_encodings.append(encodings[0])
        known_face_names.append(name)
    else:
        print(f"[WARNING] {name} 얼굴을 인식하지 못함")

# 등록할 얼굴들
register_face("me.jpg", "효정")
register_face("friend.jpg", "Friend")


# -------------------------------------
# 2. 웹캠 실행
# -------------------------------------
video = cv2.VideoCapture(0)

while True:
    ret, frame = video.read()
    if not ret:
        break

    # 성능 향상을 위해 1/4 크기로 축소해서 처리
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small_frame = small_frame[:, :, ::-1]  # BGR → RGB

    # -------------------------------------
    # 3. 얼굴 위치 + 인코딩 찾기
    # -------------------------------------
    face_locations = face_recognition.face_locations(rgb_small_frame)
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

    # -------------------------------------
    # 4. 얼굴 비교해서 이름 확인
    # -------------------------------------
    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):

        matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
        name = "Unknown"

        # 가장 유사한 얼굴 찾기
        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
        if len(face_distances) > 0:
            best_match = face_distances.argmin()
            if matches[best_match]:
                name = known_face_names[best_match]

        # 1/4 줄인 영상 → 다시 확대 (원래 크기 좌표로 변환)
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        # -------------------------------------
        # 5. 화면에 사각형 + 이름 표시
        # -------------------------------------
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
        cv2.putText(frame, name, (left + 6, bottom - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # -------------------------------------
    # 6. 출력
    # -------------------------------------
    cv2.imshow("Webcam - Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()
