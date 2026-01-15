import tkinter as tk
from tkinter import Toplevel
from tkinter import filedialog
import cv2
import numpy as np
import threading
import time
import configparser
from PIL import Image, ImageTk

# 產生黑底 frame
def get_black_frame():
    return np.zeros((480, 640, 3), dtype=np.uint8)  # BGR 黑畫面

# =========================================================
# Setting Camera Thread
# =========================================================
class SettingCameraThread(threading.Thread):
    def __init__(self, frame_setter, roi_getter):
        # super().__init__()
        # self.update_callback = update_callback
        # self.roi_getter = roi_getter
        # self.running = True
        super().__init__(daemon=True)
        self.frame_setter = frame_setter
        self.roi_getter = roi_getter
        self.running = True
        # 嘗試開相機，失敗就不影像更新
        try:
            self.cap = cv2.VideoCapture(0)
            self.available = self.cap.isOpened()
        except:
            self.available = False
            self.cap = None

    def run(self):
        while self.running:
            if self.available:
                ret, frame = self.cap.read()
                if not ret:
                    frame = get_black_frame()
            else:
                frame = get_black_frame()

            # 取得 ROI
            roi = self.roi_getter()
            if roi is not None:
                x, y, w, h = roi
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)

            # self.update_callback(frame)
            self.frame_setter(frame)
            time.sleep(0.03)

    def stop(self):
        self.running = False
        if self.cap is not None and self.available:
            self.cap.release()

# =========================================================
# 設定 UI
# =========================================================
class SettingUI:
    def __init__(self, master, mode="video"):
        self.mode = mode

        self.top = Toplevel(master)
        self.top.title("ROI Settings")
        self.top.geometry("800x600")
        self.top.resizable(False, False)

        # ================= ROI data =================
        self.roi_total = 0
        self.current_roi_index = 0
        self.roi_list = []

        # ================= Image data =================
        self.base_image = None
        self.orig_image = None  # 原始圖片
        self.display_image = None  # 顯示用圖片
        self.scale = 1.0
        self.offset_x = 0
        self.offset_y = 0

        # ================= Camera display =================
        self.frame_center = tk.Frame(self.top, width=640, height=480, bg="black")
        self.frame_center.place(x=10, y=10)

        self.image_label = tk.Label(self.frame_center)
        self.image_label.pack()

        self.latest_frame = None
        self.update_ui_loop()

        # ================= Image mode button =================
        if self.mode == "image":
            tk.Button(
                self.top,
                text="Load Image",
                command=self.load_image,
                width=12
            ).place(x=660, y=520)

        # ================= ROI controls =================
        tk.Label(self.top, text="ROI Count:").place(x=660, y=20)
        self.txt_roi_total = tk.Entry(self.top, width=5)
        self.txt_roi_total.place(x=730, y=20)

        self.slider_x = tk.Scale(self.top, from_=0, to=639, orient="horizontal", label="X")
        self.slider_x.place(x=660, y=60)

        self.slider_y = tk.Scale(self.top, from_=0, to=479, orient="horizontal", label="Y")
        self.slider_y.place(x=660, y=160)

        self.slider_w = tk.Scale(self.top, from_=1, to=640, orient="horizontal", label="Width")
        self.slider_w.place(x=660, y=260)

        self.slider_h = tk.Scale(self.top, from_=1, to=480, orient="horizontal", label="Height")
        self.slider_h.place(x=660, y=360)

        # image mode → slider 變動即時重畫
        if self.mode == "image":
            for s in (self.slider_x, self.slider_y, self.slider_w, self.slider_h):
                s.config(command=lambda e: self.refresh_pic())

        # ================= Buttons =================
        tk.Button(self.top, text="Next ROI", command=self.save_roi, width=10).place(x=660, y=460)
        tk.Button(self.top, text="Setup", command=self.finish, width=10).place(x=730, y=460)

        # ================= Camera thread =================
        if self.mode == "video":
            self.cam_thread = SettingCameraThread(self.update_image, self.get_current_roi)
            self.cam_thread.start()
        else:
            self.cam_thread = None
            self.show_black_image()

        self.top.protocol("WM_DELETE_WINDOW", self.close)

    def update_ui_loop(self):
        if self.latest_frame is not None:
            self.update_image(self.latest_frame)
        self.top.after(30, self.update_ui_loop)

    # ======================================================
    # Image / ROI functions
    # ======================================================
    def show_black_image(self):
        self.update_image(get_black_frame())

    def load_image(self):
        from tkinter import filedialog

        path = filedialog.askopenfilename(
            filetypes=[("Image Files", "*.jpg *.png *.bmp")]
        )
        if not path:
            return

        img = cv2.imread(path)
        if img is None:
            return

        self.orig_image = img
        self.prepare_display_image()
        self.refresh_pic()

    def prepare_display_image(self):
        h, w = self.orig_image.shape[:2]

        scale_w = 640 / w
        scale_h = 480 / h
        self.scale = min(scale_w, scale_h)

        new_w = int(w * self.scale)
        new_h = int(h * self.scale)

        resized = cv2.resize(self.orig_image, (new_w, new_h))

        self.offset_x = (640 - new_w) // 2
        self.offset_y = (480 - new_h) // 2

        canvas = get_black_frame()
        canvas[self.offset_y:self.offset_y + new_h,
        self.offset_x:self.offset_x + new_w] = resized

        self.display_image = canvas

    def refresh_pic(self):
        if self.display_image is None:
            frame = get_black_frame()
        else:
            frame = self.display_image.copy()

        dx, dy, dw, dh = self.get_current_roi()

        cv2.rectangle(
            frame,
            (dx, dy),
            (dx + dw, dy + dh),
            (0, 0, 255),
            2
        )

        self.update_image(frame)

    def get_current_roi(self):
        return (
            int(self.slider_x.get()),
            int(self.slider_y.get()),
            int(self.slider_w.get()),
            int(self.slider_h.get()),
        )

    def update_image(self, frame):
        # frame 一定是 BGR
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        self.imgtk = ImageTk.PhotoImage(pil_img)
        self.image_label.config(image=self.imgtk)

    # ======================================================
    # ROI save / config
    # ======================================================
    def save_roi(self):
        if self.roi_total == 0:
            self.roi_total = int(self.txt_roi_total.get())

        dx, dy, dw, dh = self.get_current_roi()

        # 還原成原圖座標
        ix = int((dx - self.offset_x) / self.scale)
        iy = int((dy - self.offset_y) / self.scale)
        iw = int(dw / self.scale)
        ih = int(dh / self.scale)

        self.roi_list.append((ix, iy, iw, ih))
        self.current_roi_index += 1

        print(f"Saved ROI (image): {(ix, iy, iw, ih)}")

        if self.current_roi_index >= self.roi_total:
            print("All ROI set.")

    def finish(self):
        if not self.roi_list:
            print("No ROI saved.")
            return

        config = configparser.ConfigParser()
        config["ROI"] = {}

        for i, (x, y, w, h) in enumerate(self.roi_list):
            config["ROI"][f"roi{i}"] = f"{x},{y},{w},{h}"

        with open("config.ini", "w") as f:
            config.write(f)

        print("ROI saved to config.ini")
        self.close()

    # ======================================================
    # Close
    # ======================================================
    def close(self):
        if self.cam_thread:
            self.cam_thread.stop()
        self.top.destroy()


# =========================================================
# 主 UI
# =========================================================
class MainUI:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Main UI")
        self.root.geometry("800x600")
        self.root.resizable(False, False)

        # 黑畫面區
        self.frame_center = tk.Frame(self.root, width=640, height=480, bg="black")
        self.frame_center.place(x=80, y=10)  # 中央位置
        self.image_label = tk.Label(self.frame_center)
        self.image_label.pack()

        self.show_black_image()

        tk.Button(self.root, text="video setting", command=self.open_video_setting, width=12).place(x=250, y=520)
        tk.Button(self.root, text="pic setting", command=self.open_pic_setting, width=12).place(x=380, y=520)

        self.root.mainloop()

    def show_black_image(self):
        frame = get_black_frame()
        self.update_image(frame)

    def update_image(self, frame):
        cv2image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = cv2.resize(cv2image, (640, 480))
        self.imgtk = tk.PhotoImage(data=cv2.imencode(".png", img)[1].tobytes())
        self.image_label.config(image=self.imgtk)

    def open_video_setting(self):
        SettingUI(self.root, mode="video")

    def open_pic_setting(self):
        SettingUI(self.root, mode="image")


# =========================================================
MainUI()