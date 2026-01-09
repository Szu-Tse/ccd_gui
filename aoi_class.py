import cv2
import time
import threading
import queue
import os
import configparser

class AOIMethod:
    def __init__(self, input_mode="camera", input_dir=None, roi_config="config.ini"):
        self.input_mode = input_mode
        self.input_dir = input_dir
        self.rois = []

        # ===== ROI from config =====
        self.load_roi_config(roi_config)

        # ===== AOI parameters =====
        self.THRESH = 200
        self.WHITE_RATIO_TH = 0.10

        # ===== Producer / Consumer =====
        self.frame_q = queue.Queue(maxsize=2)
        self.running = False

        # 根據 ROI 數量初始化狀態
        self.prev_state = [None] * len(self.rois)
        # self.toggle_count = [0] * len(self.rois)

        self.THRESH = 200  # LCD 亮段 threshold
        self.MIN_CONTOUR_AREA = 20  # 過濾雜訊
        self.MIN_OBJECTS = 1  # 至少幾個亮物件
        self.AREA_RATIO_TH = 0.15  # 亮區面積占比

        # ===== 控制 =====
        self.max_frames = 60
        self.frame_count = 0

    def load_roi_config(self, path="config.ini"):
        config = configparser.ConfigParser()
        config.read(path)

        if "ROI" not in config:
            raise ValueError("No [ROI] section in config.ini")

        for key in sorted(config["ROI"].keys()):
            x, y, w, h = map(int, config["ROI"][key].split(","))
            self.rois.append((x, y, w, h))

        if not self.rois:
            raise ValueError("No ROI found in config.ini")

        print(f"Loaded {len(self.rois)} ROI from config.ini")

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

            frame = self.draw_roi(frame)

            filename = f"{save_dir}/frame_{self.frame_count}.jpg"
            cv2.imwrite(filename, frame)

            if self.frame_count >= self.max_frames:
                self.running = False
                break

        cv2.destroyAllWindows()

    # =================================================
    # AOI：ROI + Blink 判斷
    # =================================================
    def draw_roi(self, img):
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
                roi, self.THRESH, 255, cv2.THRESH_BINARY
            )

            # ---------- Contour 分析 ----------
            contours, _ = cv2.findContours(
                th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            valid_areas = []
            total_area = 0

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area >= self.MIN_CONTOUR_AREA:  # 雜訊過濾
                    valid_areas.append(area)
                    total_area += area

            obj_count = len(valid_areas)
            roi_area = roi.shape[0] * roi.shape[1]
            area_ratio = total_area / roi_area if roi_area > 0 else 0

            # ---------- 狀態判斷（可依需求調） ----------
            curr_state = (
                "ON"
                if obj_count >= self.MIN_OBJECTS
                   and area_ratio >= self.AREA_RATIO_TH
                else "OFF"
            )


            # ---------- 狀態切換計數 ----------
            if self.prev_state[i] is None:
                self.prev_state[i] = curr_state
            elif curr_state != self.prev_state[i]:
                self.prev_state[i] = curr_state

            # ---------- Debug Overlay ----------
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 1)
            cv2.putText(
                img,
                f"{curr_state} C:{obj_count} R:{area_ratio:.2f}",
                (x1, max(0, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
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
                print(f"LED {i+1}: toggle={state}")
                print("RESULT: FAIL")
                return "FAIL"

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
    aoimethod = AOIMethod()
    aoimethod.run()