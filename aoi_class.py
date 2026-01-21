import cv2
import time
import threading
import queue
import os
import configparser
import numpy as np
from datetime import datetime
import json

class AOISystemControl:
    def __init__(self, input_mode="camera", input_dir=None, roi_config="roi_config.ini"):
        self.input_mode = input_mode
        self.input_dir = input_dir
        self.GROUP1_RESULT = "None"
        self.rois = []

        # ===== ROI from config =====
        self.load_roi_config(roi_config)

        # 根據 ROI 數量初始化狀態
        self.prev_state = [None] * len(self.rois)
        # self.toggle_count = [0] * len(self.rois)

        # ===== Producer / Consumer =====
        self.frame_q = queue.Queue(maxsize=2)
        self.running = False

        # ===== AOI parameters =====
        self.load_aoi_param()
        # self.THRESH = 200  # LCD 亮段 threshold
        # self.MIN_CONTOUR_AREA = 1  # 過濾雜訊
        # self.MIN_OBJECTS = 1  # 至少幾個亮物件
        # self.BRIGHT_AREA = 1000  # 亮區面積占比

        # ===== 控制 =====
        self.max_frames = 60
        self.frame_count = 0

    def get_default_group_param(self):
        return {
            "THRESH": "160",
            "MIN_CONTOUR_AREA": "1",
            "MIN_OBJECTS": "1",
            "BRIGHT_AREA": "1000",
            "BRIGHT_TOL": "100",
            "GROUP_RESULT": "None"
        }

    def ensure_group_exists(self, path, group_name):
        config = configparser.ConfigParser()

        if os.path.exists(path):
            config.read(path)

        if group_name not in config:
            config[group_name] = self.get_default_group_param()
            with open(path, "w") as f:
                config.write(f)
            print(f"[INFO] Created [{group_name}] in {path}")

    def create_default_aoi_param_file(self, path):
        config = configparser.ConfigParser()
        defaults = self.get_default_group_param()

        for section, params in defaults.items():
            config[section] = params

        with open(path, "w") as f:
            config.write(f)

        print(f"[INFO] Created default AOI param file: {path}")

    def load_aoi_param(self, path="aoi_param.ini", group="Group_1"):
        self.ensure_group_exists(path, group)

        config = configparser.ConfigParser()
        config.read(path)

        self.THRESH = config.getint(group, "THRESH", fallback=160)
        self.MIN_CONTOUR_AREA = config.getint(group, "MIN_CONTOUR_AREA", fallback=1)
        self.MIN_OBJECTS = config.getint(group, "MIN_OBJECTS", fallback=1)
        self.BRIGHT_AREA = config.getint(group, "BRIGHT_AREA", fallback=1000)
        self.BRIGHT_TOL = config.getint(group, "BRIGHT_TOL", fallback=100)
        self.GROUP_RESULT = config.get(group, "GROUP_RESULT", fallback="None")

        print(f"[INFO] AOI params loaded: {group}")

    def load_roi_config(self, path="roi_config.ini", group="Group_1"):
        config = configparser.ConfigParser()
        config.read(path)

        if group not in config:
            raise ValueError(f"No [{group}] section in roi_config.ini")

        for key in sorted(config[group].keys()):
            x, y, w, h = map(int, config[group][key].split(","))
            self.rois.append((x, y, w, h))

        if not self.rois:
            raise ValueError("No ROI found in roi_config.ini")

        print(f"Loaded {len(self.rois)} ROI from roi_config.ini")

    def save_group_result(self, path="aoi_param.ini", group="Group_1", result="None"):
        config = configparser.ConfigParser()
        config.read(path)

        if group not in config:
            raise ValueError(f"{group} not found in {path}")

        config[group]["GROUP_RESULT"] = str(result)

        with open(path, "w") as f:
            config.write(f)

        print(f"[INFO] {group} result updated -> {result}")

    # =================================================
    # Producer：Read Picture Thread
    # =================================================
    def folder_loop(self):
        image_files = sorted([
            os.path.join(self.input_dir, f)
            for f in os.listdir(self.input_dir)
            if f.lower().endswith((".jpg", ".png", ".bmp"))
        ])

        for img_path in image_files:
            if not self.running or self.frame_count >= self.max_frames:
                break

            frame = cv2.imread(img_path)
            if frame is None:
                continue

            if self.frame_q.full():
                try:
                    self.frame_q.get_nowait()
                except queue.Empty:
                    pass

            self.frame_q.put(frame)

            # Debug 時可以慢一點看
            time.sleep(0.03)  # 模擬 30fps

        self.running = False

    def capture_single_frame(self):
        """
        開啟相機拍一張圖，並回傳 BGR 圖像
        """
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera")

        ret, frame = cap.read()
        cap.release()

        if not ret:
            raise RuntimeError("Failed to capture frame")

        return frame
    # =================================================
    # Producer：Camera Thread（只負責取圖）
    # =================================================
    def camera_loop(self):
        cap = cv2.VideoCapture(0)
        fps = 30
        interval = 1.0 / fps

        while self.running:
            t0 = time.time()
            ret, frame = cap.read()
            if not ret:
                continue

            # 只保留最新 frame
            if self.frame_q.full():
                try:
                    self.frame_q.get_nowait()
                except queue.Empty:
                    pass

            self.frame_q.put(frame)

            elapsed = time.time() - t0
            if elapsed < interval:
                time.sleep(interval - elapsed)

        cap.release()

    # =================================================
    # Consumer：AOI Thread（慢也沒關係）
    # =================================================
    def aoi_loop(self):
        save_dir = "aoi_frames"
        os.makedirs(save_dir, exist_ok=True)

        while self.running:
            if self.frame_q.empty():
                time.sleep(0.001)
                continue

            frame = self.frame_q.get()
            self.frame_count += 1

            frame = self.roi_inspection(frame)

            filename = f"{save_dir}/frame_{self.frame_count}.jpg"
            cv2.imwrite(filename, frame)

            if self.frame_count >= self.max_frames:
                self.running = False
                break

        cv2.destroyAllWindows()

    # =================================================
    # AOI：ROI + Blink 判斷
    # =================================================
    def roi_inspection(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        for i, (x, y, w, h) in enumerate(self.rois):
            # ---------- ROI 防呆 ----------
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(x + w, gray.shape[1])
            y2 = min(y + h, gray.shape[0])

            roi = gray[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            # ---------- 二值化 ----------
            _, th = cv2.threshold(
                roi, 160, 255, cv2.THRESH_BINARY
            )

            # ---------- Opening（去雜點） ----------
            # kernel = cv2.getStructuringElement(
            #     cv2.MORPH_RECT,
            #     (2,2)
            # )
            # th_open = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)

            cv2.imshow("th", th)
            cv2.waitKey()

            # ---------- Contour 分析 ----------
            # contours, _ = cv2.findContours(
            #     th_open, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            # )

            # valid_areas = []
            valid_contours = []
            total_area = 0
            bright_area = cv2.countNonZero(th)
            print(f"area:{bright_area}")

            # for cnt in contours:
            #     area = cv2.contourArea(cnt)
            #     if area >= self.MIN_CONTOUR_AREA:  # 雜訊過濾
            #         # valid_areas.append(area)
            #         valid_contours.append(cnt)
            #         total_area += area
            #
            # obj_count = len(valid_contours)
            # roi_area = roi.shape[0] * roi.shape[1]
            # area_ratio = total_area / roi_area if roi_area > 0 else 0

            # ---------- 狀態判斷（可依需求調） ----------
            # curr_state = (
            #     "ON"
            #     if obj_count >= self.MIN_OBJECTS
            #        and area_ratio >= self.AREA_RATIO_TH
            #     else "OFF"
            # )
            if abs(bright_area - self.BRIGHT_AREA) <= self.BRIGHT_TOL:
                curr_state = "ON"
            else:
                curr_state = "OFF"


            # ---------- 狀態切換計數 ----------
            if self.prev_state[i] is None:
                self.prev_state[i] = curr_state
            elif curr_state != self.prev_state[i]:
                self.prev_state[i] = curr_state

            # ---------- Debug Overlay ----------
            # ROI 框
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 1)

            # Contour 畫回「原圖座標」
            # for cnt in valid_contours:
            #     cnt_shifted = cnt + np.array([[[x1, y1]]], dtype=cnt.dtype)
            #     cv2.drawContours(img, [cnt_shifted], -1, (0, 255, 0), 1)

            cv2.putText(
                img,
                f"{curr_state}",
                (x1, max(0, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.3,
                (0, 0, 255),
                1
            )

        return img

    # =================================================
    # 結果判斷
    # =================================================
    def final_result(self):

        for i, state in enumerate(self.prev_state):
            if state == "OFF":
                self.save_group_result(result="FAIL")
                print(f"LCD {i+1}: {state}")
                print("RESULT: FAIL")
                return "FAIL"

        self.save_group_result(result="PASS")
        print("ALL LCD ON")
        print("RESULT: PASS")
        return "PASS"

    # =================================================
    # 對外啟動 API
    # =================================================
    def run(self):
        self.running = True

        if self.input_mode == "camera":
            t_src = threading.Thread(target=self.camera_loop)
        elif self.input_mode == "folder":
            t_src = threading.Thread(target=self.folder_loop)
        else:
            raise ValueError("Unknown input_mode")

        t_aoi = threading.Thread(target=self.aoi_loop)

        t_src.start()
        t_aoi.start()

        t_src.join()
        t_aoi.join()

        return self.final_result()

if __name__ == "__main__":
    aoimethod = AOISystemControl(input_mode="folder", input_dir="C:/Users/IEC140492/Pictures/LCD")
    aoimethod.run()