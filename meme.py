import cv2
import mediapipe as mp
import math

# โหลด mediapipe modules
mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_detection
mp_draw = mp.solutions.drawing_utils

# โหลดรูป
img_no_hand = cv2.imread("img1.jpg")
img_point_up = cv2.imread("img2.jpg")
img_finger_on_mouth = cv2.imread("img3.jpg")  # ✅ รูปที่ 3

def distance(p1, p2):
    """คำนวณระยะระหว่างจุดสองจุด"""
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("❌ ไม่สามารถเปิดกล้องได้")
        return

    # ตัวตรวจจับ
    hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5)
    face = mp_face.FaceDetection(min_detection_confidence=0.6)

    print("✅ เปิดกล้องสำเร็จ — กด 'q' เพื่อปิด")

    # ให้หน้าต่างปรับขนาดได้
    cv2.namedWindow("Camera with Detection", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Result Image", cv2.WINDOW_NORMAL)

    result_size = (800, 600)
    current_img = img_no_hand.copy()

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        hand_results = hands.process(rgb)
        face_results = face.process(rgb)

        hand_detected = False
        pointing_up = False
        hand_near_face = False
        finger_on_mouth = False

        face_center = None
        mouth_center = None

        # ตรวจจับใบหน้า
        if face_results.detections:
            for detection in face_results.detections:
                bbox = detection.location_data.relative_bounding_box
                h, w, _ = frame.shape
                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                w_box = int(bbox.width * w)
                h_box = int(bbox.height * h)
                face_center = (x + w_box // 2, y + h_box // 2)

                # ✅ คำนวณตำแหน่งปาก (ประมาณ 65% จากบนกรอบหน้า)
                mouth_center = (face_center[0], y + int(h_box * 0.65))

                # วาดกรอบและจุดปาก
                cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)
                cv2.circle(frame, mouth_center, 5, (0, 0, 255), -1)

        # ตรวจจับมือ
        if hand_results.multi_hand_landmarks:
            hand_detected = True
            for hand_landmarks in hand_results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                h, w, _ = frame.shape
                landmarks = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks.landmark]

                tip_index = landmarks[8]
                base_index = landmarks[5]

                # ตรวจว่าชี้นิ้วขึ้นไหม
                if tip_index[1] < base_index[1]:
                    pointing_up = True

                # ตรวจว่านิ้วอยู่ใกล้หน้าไหม
                if face_center:
                    dist = distance(tip_index, face_center)
                    if dist < 120:
                        hand_near_face = True

                # ✅ ตรวจว่านิ้วอยู่บนปากไหม
                if mouth_center:
                    dist_mouth = distance(tip_index, mouth_center)
                    if dist_mouth < 70:  # ระยะใกล้ปาก
                        finger_on_mouth = True
                        cv2.circle(frame, tip_index, 10, (255, 0, 255), -1)

        # ✅ เงื่อนไขเลือกรูป
        if not hand_detected:
            current_img = img_no_hand.copy()
        elif finger_on_mouth:
            current_img = img_finger_on_mouth.copy()
        elif pointing_up and not hand_near_face:
            current_img = img_point_up.copy()
        else:
            current_img = img_no_hand.copy()

        # ✅ ขยายภาพก่อนแสดงผล
        display_img = cv2.resize(current_img, result_size)

        # แสดงผล
        cv2.imshow("Camera with Detection", frame)
        cv2.imshow("Result Image", display_img)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
