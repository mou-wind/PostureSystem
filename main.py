
import sys
import cv2
import mediapipe as mp
import numpy as np
import time
import os

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QGridLayout, QMessageBox
)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap, QFont


mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils
mp_selfie = mp.solutions.selfie_segmentation
mp_face = mp.solutions.face_mesh

left_eye = [33, 160, 158, 133, 153, 144]
right_eye = [362, 385, 387, 263, 373, 380]


def get_eye_value(face, points, w, h):
    p = []

    for i in points:
        x = int(face.landmark[i].x * w)
        y = int(face.landmark[i].y * h)
        p.append((x, y))

    width = np.linalg.norm(np.array(p[0]) - np.array(p[3]))
    height1 = np.linalg.norm(np.array(p[1]) - np.array(p[5]))
    height2 = np.linalg.norm(np.array(p[2]) - np.array(p[4]))

    if width == 0:
        return 0

    return (height1 + height2) / (2 * width)


def get_gaze(face, iris_id, corner1, corner2, top, bottom):
    iris = face.landmark[iris_id]
    p1 = face.landmark[corner1]
    p2 = face.landmark[corner2]
    pt = face.landmark[top]
    pb = face.landmark[bottom]

    eye_w = abs(p2.x - p1.x)
    eye_h = abs(pb.y - pt.y)

    if eye_w == 0 or eye_h == 0:
        return 0.5, 0.5

    x = (iris.x - min(p1.x, p2.x)) / eye_w
    y = (iris.y - min(pt.y, pb.y)) / eye_h

    return x, y


def get_head_pose(face, w, h):
    ids = [1, 152, 33, 263, 61, 291]

    points_2d = np.array([
        [face.landmark[i].x * w, face.landmark[i].y * h]
        for i in ids
    ], dtype=np.float64)

    points_3d = np.array([
        [0, 0, 0],
        [0, -330, -65],
        [-225, 170, -135],
        [225, 170, -135],
        [-150, -150, -125],
        [150, -150, -125]
    ], dtype=np.float64)

    focal = w
    center = (w / 2, h / 2)

    camera = np.array([
        [focal, 0, center[0]],
        [0, focal, center[1]],
        [0, 0, 1]
    ], dtype=np.float64)

    dist = np.zeros((4, 1))

    success, rotation, translation = cv2.solvePnP(
        points_3d,
        points_2d,
        camera,
        dist,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return None

    matrix, _ = cv2.Rodrigues(rotation)
    angles = cv2.RQDecomp3x3(matrix)[0]

    return angles



def change_bg(img, color, segment):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = segment.process(rgb)

    mask = result.segmentation_mask
    mask = np.clip(mask, 0, 1)

    mask = (mask * 255).astype(np.uint8)

    mask = cv2.medianBlur(mask, 5)

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    mask = cv2.GaussianBlur(mask, (3, 3), 0)

    alpha = mask.astype(np.float32) / 255.0
    alpha = np.expand_dims(alpha, axis=2)

    bg = np.full(img.shape, color, dtype=np.uint8)
    output = img.astype(np.float32) * alpha + bg.astype(np.float32) * (1 - alpha)

    return np.clip(output, 0, 255).astype(np.uint8), mask.astype(np.float32) / 255.0



def crop_photo(img, size, mask):
    h, w = img.shape[:2]
    ratio = 295 / 413

    if mask is not None:
        ys, xs = np.where(mask > 0.2)

        if len(xs) > 0 and len(ys) > 0:
            x_min = xs.min()
            x_max = xs.max()
            y_min = ys.min()
            y_max = ys.max()

            person_w = x_max - x_min
            person_h = y_max - y_min

            center_x = (x_min + x_max) // 2
            center_y = (y_min + y_max) // 2

            crop_h = max(person_h * 1.15, person_w / ratio * 1.12)
            crop_h = min(crop_h, h)

            crop_w = crop_h * ratio

            if crop_w > w:
                crop_w = w
                crop_h = crop_w / ratio

            x1 = int(center_x - crop_w / 2)
            y1 = int(center_y - crop_h / 2)

            x1 = max(0, min(x1, w - int(crop_w)))
            y1 = max(0, min(y1, h - int(crop_h)))

            img = img[
                y1:y1 + int(crop_h),
                x1:x1 + int(crop_w)
            ]

    if size == "1":
        img = cv2.resize(img, (295, 413), interpolation=cv2.INTER_AREA)
    else:
        img = cv2.resize(img, (413, 579), interpolation=cv2.INTER_AREA)

    return img


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("智能仪态校准与证件照辅助系统")
        self.setMinimumSize(1100, 720)

        self.cap = cv2.VideoCapture(0)

        self.pose = mp_pose.Pose(
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.face_mesh = mp_face.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.segment = mp_selfie.SelfieSegmentation(model_selection=1)

        self.stable_start = None
        self.countdown_start = None
        self.captured = False

        self.photo = None
        self.raw_photo = None
        self.full_photo = None
        self.person_mask = None

        self.bg_color = (255, 255, 255)
        self.bg_name = "白色"
        self.size_name = None

        self.pitch_base = None
        self.pitch_values = []
        self.pitch_start = None
        self.pitch_history = []

        self.status = {}
        self.save_msg = ""

        self.init_ui()

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

    def init_ui(self):
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f3f6fb;
            }
            QLabel {
                color: #26364a;
                font-family: Microsoft YaHei;
            }
            QPushButton {
                background-color: #3478d4;
                color: white;
                border: none;
                border-radius: 7px;
                padding: 10px 18px;
                font-size: 14px;
            }
            QPushButton:hover {
                background-color: #2465bd;
            }
            QPushButton:disabled {
                background-color: #aab8ca;
            }
        """)

        root = QWidget()
        self.setCentralWidget(root)

        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(25, 20, 25, 20)
        main_layout.setSpacing(15)

        title = QLabel("智能仪态校准与证件照辅助系统")
        title.setAlignment(Qt.AlignCenter)
        title.setFont(QFont("Microsoft YaHei", 22, QFont.Bold))
        title.setStyleSheet("color: #245b9e;")
        main_layout.addWidget(title)

        subtitle = QLabel("实时仪态检测 · 自动拍摄 · 证件照制作")
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle.setStyleSheet("color: #718096; font-size: 13px;")
        main_layout.addWidget(subtitle)

        content = QHBoxLayout()
        content.setSpacing(20)

        left_layout = QVBoxLayout()

        camera_title = QLabel("实时摄像头")
        camera_title.setFont(QFont("Microsoft YaHei", 14, QFont.Bold))

        self.camera_label = QLabel("正在打开摄像头...")
        self.camera_label.setAlignment(Qt.AlignCenter)
        self.camera_label.setMinimumSize(640, 480)
        self.camera_label.setStyleSheet("""
            background-color: #17283d;
            color: white;
            border-radius: 12px;
        """)

        left_layout.addWidget(camera_title)
        left_layout.addWidget(self.camera_label)

        content.addLayout(left_layout, 3)

        right_layout = QVBoxLayout()
        right_layout.setSpacing(12)

        result_title = QLabel("仪态检测结果")
        result_title.setFont(QFont("Microsoft YaHei", 16, QFont.Bold))
        right_layout.addWidget(result_title)

        self.result_labels = {}

        names = [
            ("eye", "眼睛状态"),
            ("shoulder", "肩膀水平"),
            ("position", "头部居中"),
            ("pitch", "头部俯仰"),
            ("yaw", "头部方向"),
            ("roll", "头部倾斜"),
            ("overall", "综合评价")
        ]

        for key, name in names:
            item = QWidget()
            item.setStyleSheet("""
                background-color: white;
                border-radius: 8px;
            """)

            item_layout = QVBoxLayout(item)
            item_layout.setContentsMargins(12, 9, 12, 9)

            name_label = QLabel(name)
            name_label.setStyleSheet("color: #718096; font-size: 12px;")

            value_label = QLabel("等待检测")
            value_label.setFont(QFont("Microsoft YaHei", 11, QFont.Bold))
            value_label.setStyleSheet("color: #d18a24;")

            item_layout.addWidget(name_label)
            item_layout.addWidget(value_label)

            right_layout.addWidget(item)
            self.result_labels[key] = value_label

        self.info_label = QLabel("请正对摄像头，保持自然站姿")
        self.info_label.setWordWrap(True)
        self.info_label.setStyleSheet("""
            background-color: #e4effc;
            color: #245b9e;
            border-radius: 8px;
            padding: 12px;
            font-size: 13px;
        """)
        right_layout.addWidget(self.info_label)

        right_layout.addStretch()

        content.addLayout(right_layout, 2)
        main_layout.addLayout(content)

        control_layout = QHBoxLayout()
        control_layout.setSpacing(10)

        self.red_btn = QPushButton("红色背景")
        self.blue_btn = QPushButton("蓝色背景")
        self.white_btn = QPushButton("白色背景")
        self.one_btn = QPushButton("一寸照片")
        self.two_btn = QPushButton("二寸照片")
        self.save_btn = QPushButton("保存照片")
        self.retake_btn = QPushButton("重新拍摄")

        self.red_btn.clicked.connect(lambda: self.change_background((60, 60, 220), "红色"))
        self.blue_btn.clicked.connect(lambda: self.change_background((220, 120, 40), "蓝色"))
        self.white_btn.clicked.connect(lambda: self.change_background((255, 255, 255), "白色"))

        self.one_btn.clicked.connect(lambda: self.change_size("1"))
        self.two_btn.clicked.connect(lambda: self.change_size("2"))

        self.save_btn.clicked.connect(self.save_photo)
        self.retake_btn.clicked.connect(self.retake_photo)

        for btn in [
            self.red_btn, self.blue_btn, self.white_btn,
            self.one_btn, self.two_btn, self.save_btn,
            self.retake_btn
        ]:
            control_layout.addWidget(btn)

        main_layout.addLayout(control_layout)

        self.photo_info = QLabel("背景：白色    照片尺寸：尚未选择")
        self.photo_info.setAlignment(Qt.AlignCenter)
        self.photo_info.setStyleSheet("color: #718096; font-size: 13px;")
        main_layout.addWidget(self.photo_info)

        self.set_controls_enabled(False)

    def set_controls_enabled(self, enabled):
        for btn in [
            self.red_btn, self.blue_btn, self.white_btn,
            self.one_btn, self.two_btn, self.save_btn
        ]:
            btn.setEnabled(enabled)

        self.retake_btn.setEnabled(enabled)

    def show_image(self, img):
        if img is None:
            return

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, c = rgb.shape

        qimg = QImage(
            rgb.data, w, h, c * w, QImage.Format_RGB888
        ).copy()

        pixmap = QPixmap.fromImage(qimg)

        self.camera_label.setPixmap(
            pixmap.scaled(
                self.camera_label.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
        )

    def set_status(self, key, msg, good=None):
        label = self.result_labels[key]
        label.setText(msg)

        if good is True:
            label.setStyleSheet("color: #1c9b65;")
        elif good is False:
            label.setStyleSheet("color: #d94b4b;")
        else:
            label.setStyleSheet("color: #d18a24;")

    def update_frame(self):
        if self.captured:
            if self.photo is not None:
                self.show_image(self.photo)
            return

        ret, raw_frame = self.cap.read()

        if not ret:
            self.info_label.setText("摄像头画面获取失败，请检查摄像头连接")
            return

        frame = cv2.flip(raw_frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        result = self.pose.process(rgb)
        face_result = self.face_mesh.process(rgb)

        self.set_status("eye", "等待检测")
        self.set_status("shoulder", "等待检测")
        self.set_status("position", "等待检测")
        self.set_status("pitch", "等待检测")
        self.set_status("yaw", "等待检测")
        self.set_status("roll", "等待检测")
        self.set_status("overall", "正在检测")

        if result.pose_landmarks:
            mp_draw.draw_landmarks(
                frame,
                result.pose_landmarks,
                mp_pose.POSE_CONNECTIONS
            )

            points = result.pose_landmarks.landmark

            left = points[mp_pose.PoseLandmark.LEFT_SHOULDER]
            right = points[mp_pose.PoseLandmark.RIGHT_SHOULDER]
            nose = points[mp_pose.PoseLandmark.NOSE]

            shoulder_diff = abs(left.y - right.y)
            center_x = (left.x + right.x) / 2
            head_diff = nose.x - center_x

            shoulder_good = shoulder_diff < 0.03
            position_good = abs(head_diff) < 0.04

            if shoulder_good:
                self.set_status("shoulder", "正常", True)
            else:
                self.set_status("shoulder", "请调整肩膀", False)

            if position_good:
                self.set_status("position", "头部居中", True)
            elif head_diff < 0:
                self.set_status("position", "请向右移动头部", False)
            else:
                self.set_status("position", "请向左移动头部", False)

            eyes_good = False
            face_detected = False
            yaw_good = False
            roll_good = False
            pitch_good = False
            current_pitch = None

            if face_result.multi_face_landmarks:
                face_detected = True
                face = face_result.multi_face_landmarks[0]
                h, w = frame.shape[:2]

                left_value = get_eye_value(face, left_eye, w, h)
                right_value = get_eye_value(face, right_eye, w, h)

                left_x, left_y = get_gaze(face, 468, 33, 133, 159, 145)
                right_x, right_y = get_gaze(face, 473, 362, 263, 386, 374)

                avg_x = (left_x + right_x) / 2
                avg_y = (left_y + right_y) / 2

                for i in left_eye + right_eye:
                    x = int(face.landmark[i].x * w)
                    y = int(face.landmark[i].y * h)
                    cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

                for i in [468, 473]:
                    x = int(face.landmark[i].x * w)
                    y = int(face.landmark[i].y * h)
                    cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)

                if left_value < 0.12 and right_value < 0.12:
                    eye_msg = "眼睛闭合"
                elif left_value < 0.12 or right_value < 0.12:
                    eye_msg = "请自然睁眼"
                elif avg_x < 0.38 or avg_x > 0.62:
                    eye_msg = "请看向正前方"
                elif avg_y < 0.25:
                    eye_msg = "请平视前方"
                elif avg_y > 0.75:
                    eye_msg = "请平视前方"
                else:
                    eye_msg = "正常"

                eyes_good = eye_msg == "正常"
                self.set_status("eye", eye_msg, eyes_good)

                angles = get_head_pose(face, w, h)

                if angles is not None:
                    pitch = angles[0]
                    yaw = angles[1]
                    roll = angles[2]

                    self.pitch_history.append(pitch)

                    if len(self.pitch_history) > 5:
                        self.pitch_history.pop(0)

                    current_pitch = float(np.mean(self.pitch_history))

                    yaw_good = abs(yaw) < 18
                    roll_good = abs(roll) < 12

                    if yaw_good:
                        self.set_status("yaw", "方向正常", True)
                    elif yaw > 18:
                        self.set_status("yaw", "请向左转脸", False)
                    else:
                        self.set_status("yaw", "请向右转脸", False)

                    if roll_good:
                        self.set_status("roll", "头部水平", True)
                    elif roll > 12:
                        self.set_status("roll", "请向左调整头部", False)
                    else:
                        self.set_status("roll", "请向右调整头部", False)

                    if self.pitch_base is not None:
                        pitch_diff = current_pitch - self.pitch_base
                        pitch_good = abs(pitch_diff) < 10

                        if pitch_good:
                            self.set_status("pitch", "俯仰正常", True)
                        elif pitch_diff > 10:
                            self.set_status("pitch", "请低头", False)
                        else:
                            self.set_status("pitch", "请抬头", False)
                    else:
                        self.set_status("pitch", "正在自动校准")

                else:
                    self.set_status("pitch", "无法获取头部角度", False)
                    self.set_status("yaw", "请调整面部位置", False)
                    self.set_status("roll", "请调整面部位置", False)

            else:
                self.set_status("eye", "未检测到人脸", False)
                self.set_status("pitch", "未检测到人脸", False)
                self.set_status("yaw", "未检测到人脸", False)
                self.set_status("roll", "未检测到人脸", False)

            ready_for_calibration = (
                shoulder_good
                and position_good
                and eyes_good
                and yaw_good
                and roll_good
                and current_pitch is not None
            )

            if self.pitch_base is None:
                if ready_for_calibration:
                    if self.pitch_start is None:
                        self.pitch_start = time.time()
                        self.pitch_values = []

                    self.pitch_values.append(current_pitch)

                    if time.time() - self.pitch_start >= 2 and len(self.pitch_values) >= 20:
                        if np.std(self.pitch_values) < 3:
                            self.pitch_base = float(np.median(self.pitch_values))
                            self.pitch_history = [current_pitch]
                        else:
                            self.pitch_start = time.time()
                            self.pitch_values = []
                else:
                    self.pitch_start = None
                    self.pitch_values = []

            if self.pitch_base is not None and current_pitch is not None:
                pitch_diff = current_pitch - self.pitch_base
                pitch_good = abs(pitch_diff) < 10

                if pitch_good:
                    self.set_status("pitch", "俯仰正常", True)
                elif pitch_diff > 10:
                    self.set_status("pitch", "请低头", False)
                else:
                    self.set_status("pitch", "请抬头", False)

            good = (
                shoulder_good
                and position_good
                and face_detected
                and eyes_good
                and yaw_good
                and roll_good
                and self.pitch_base is not None
                and pitch_good
            )

            if good:
                self.set_status("overall", "仪态良好", True)
                self.info_label.setText("姿态保持良好，请保持不动，准备自动拍摄")

                if self.stable_start is None:
                    self.stable_start = time.time()

                stable_time = time.time() - self.stable_start

                if stable_time >= 2:
                    if self.countdown_start is None:
                        self.countdown_start = time.time()

                    left_time = 3 - int(time.time() - self.countdown_start)

                    if left_time > 0:
                        cv2.putText(
                            frame, str(left_time), (280, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 3,
                            (0, 255, 0), 5
                        )
                    else:
                        self.raw_photo = cv2.flip(raw_frame, 1)
                        self.full_photo, self.person_mask = change_bg(
                            self.raw_photo, self.bg_color, self.segment
                        )
                        self.update_photo()
                        self.captured = True
                        self.set_controls_enabled(True)
                        self.photo_info.setText("已拍摄，请选择背景和照片尺寸")
                        self.info_label.setText("拍摄完成！可以调整背景、选择尺寸并保存照片")
                        self.show_image(self.photo)
                        return
                else:
                    cv2.putText(
                        frame, "Get ready...", (30, 350),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 255), 2
                    )
            else:
                self.stable_start = None
                self.countdown_start = None
                self.set_status("overall", "请调整仪态", False)
                self.info_label.setText("请根据右侧提示调整姿势，所有项目正常后将自动拍照")

        else:
            self.stable_start = None
            self.countdown_start = None
            self.pitch_start = None
            self.pitch_values = []

            self.set_status("overall", "未检测到身体", False)
            self.info_label.setText("请进入摄像头画面")

        if self.pitch_base is None and self.pitch_start is not None:
            left_time = max(0, 2 - (time.time() - self.pitch_start))
            cv2.putText(
                frame, "Calibrating: " + str(round(left_time, 1)),
                (30, 320), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 165, 255), 2
            )

        self.show_image(frame)

    def update_photo(self):
        if self.size_name is None:
            self.photo = self.full_photo.copy()
        else:
            self.photo = crop_photo(
                self.full_photo, self.size_name, self.person_mask
            )

    def change_background(self, color, name):
        if not self.captured:
            return

        self.bg_color = color
        self.bg_name = name

        self.full_photo, self.person_mask = change_bg(
            self.raw_photo, self.bg_color, self.segment
        )

        self.update_photo()
        self.show_image(self.photo)
        self.save_msg = ""

        self.update_photo_info()

    def change_size(self, size):
        if not self.captured:
            return

        self.size_name = size
        self.update_photo()
        self.show_image(self.photo)
        self.update_photo_info()

    def update_photo_info(self):
        if self.size_name == "1":
            size = "一寸"
        elif self.size_name == "2":
            size = "二寸"
        else:
            size = "尚未选择"

        self.photo_info.setText(
            "背景：" + self.bg_name + "    照片尺寸：" + size
        )

    def save_photo(self):
        if not self.captured:
            return

        if self.size_name is None:
            QMessageBox.warning(self, "提示", "请先选择一寸或二寸照片")
            return

        desktop = os.path.join(os.path.expanduser("~"), "Desktop")
        os.makedirs(desktop, exist_ok=True)

        if self.size_name == "1":
            filename = "ID_Photo_1inch.jpg"
        else:
            filename = "ID_Photo_2inch.jpg"

        path = os.path.join(desktop, filename)

        if cv2.imwrite(path, self.photo):
            QMessageBox.information(
                self, "保存成功", "照片已保存到桌面：\n" + path
            )
        else:
            QMessageBox.warning(self, "保存失败", "照片保存失败，请重试")

    def retake_photo(self):
        self.captured = False
        self.stable_start = None
        self.countdown_start = None

        self.photo = None
        self.raw_photo = None
        self.full_photo = None
        self.person_mask = None

        self.size_name = None
        self.save_msg = ""

        self.pitch_base = None
        self.pitch_values = []
        self.pitch_start = None
        self.pitch_history = []

        self.bg_color = (255, 255, 255)
        self.bg_name = "白色"

        self.set_controls_enabled(False)
        self.update_photo_info()
        self.info_label.setText("请正对摄像头，保持自然站姿")

    def closeEvent(self, event):
        self.timer.stop()

        if self.cap.isOpened():
            self.cap.release()

        self.pose.close()
        self.face_mesh.close()
        self.segment.close()

        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
