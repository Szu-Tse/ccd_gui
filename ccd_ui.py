import tkinter as tk
from tkinter import Toplevel
from tkinter import filedialog
import cv2
import numpy as np
import threading
import time
import configparser
from PIL import Image, ImageTk

# =========================================================
# Utils
# =========================================================
# 產生黑底 frame
def get_black_frame():
    return np.zeros((480, 640, 3), dtype=np.uint8)


# =========================================================
# Camera Thread (Setting UI only)
# =========================================================
class SettingCameraThread(threading.Thread):
    def __init__(self, frame_setter, roi_getter, size_setter):
        super().__init__(daemon=True)
        self.frame_setter = frame_setter
        self.roi_getter = roi_getter
        self.size_setter = size_setter
        self.running = True
        self.size_inited = False

        self.cap = cv2.VideoCapture(0)
        self.available = self.cap.isOpened()

    def run(self):
        while self.running:
            if self.available:
                ret, frame = self.cap.read()
                if ret and not self.size_inited:
                    h, w = frame.shape[:2]
                    self.size_setter(w, h)
                    self.size_inited = True
                if not ret:
                    frame = get_black_frame()
            else:
                frame = get_black_frame()

            self.frame_setter(frame)
            time.sleep(0.03)

    def stop(self):
        self.running = False
        if self.cap and self.available:
            self.cap.release()


# =========================================================
# Setting UI
# =========================================================
class SettingUI:
    def __init__(self, master, mode="video"):
        self.mode = mode

        self.top = Toplevel(master)
        self.top.title("ROI Settings")
        self.top.geometry("860x580")
        self.top.resizable(False, False)

        # ================= ROI Group / ROI =================
        self.roi_group_total = 0
        self.current_group_index = 0

        self.roi_total = 0
        self.current_roi_index = 0

        self.roi_groups = []   # [[(x,y,w,h), ...], [...]]
        self.current_group_rois = []

        # ================= Camera / Image info =================
        self.cam_w = None
        self.cam_h = None
        self.scale = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.disp_w = 640
        self.disp_h = 480

        self.orig_image = None
        self.latest_frame = None

        # ================= Display =================
        self.frame_center = tk.Frame(self.top, width=640, height=480, bg="black")
        self.frame_center.place(x=10, y=10)

        self.image_label = tk.Label(self.frame_center)
        self.image_label.pack()

        # ================= ROI Controls =================
        tk.Label(self.top, text="ROI Group Count").place(x=660, y=10)
        self.txt_group_total = tk.Entry(self.top, width=5)
        self.txt_group_total.place(x=780, y=10)

        tk.Label(self.top, text="ROI Count").place(x=660, y=40)
        self.txt_roi_total = tk.Entry(self.top, width=5)
        self.txt_roi_total.place(x=780, y=40)

        self.slider_x = tk.Scale(self.top, from_=0, to=639, orient="horizontal", label="X")
        self.slider_x.place(x=660, y=80)

        self.slider_y = tk.Scale(self.top, from_=0, to=479, orient="horizontal", label="Y")
        self.slider_y.place(x=660, y=170)

        self.slider_w = tk.Scale(self.top, from_=1, to=640, orient="horizontal", label="W")
        self.slider_w.place(x=660, y=260)

        self.slider_h = tk.Scale(self.top, from_=1, to=480, orient="horizontal", label="H")
        self.slider_h.place(x=660, y=350)

        for s in (self.slider_x, self.slider_y, self.slider_w, self.slider_h):
            s.config(command=lambda e: self.refresh_display())

        # ================= Buttons =================
        tk.Button(self.top, text="Next ROI", width=10, command=self.save_roi).place(x=660, y=460)
        tk.Button(self.top, text="Finish Group", width=12, command=self.finish_group).place(x=750, y=460)
        tk.Button(self.top, text="Setup", width=10, command=self.finish).place(x=750, y=500)

        if self.mode == "image":
            tk.Button(self.top, text="Load Image", width=12, command=self.load_image).place(x=660, y=540)

        # ================= Camera =================
        if self.mode == "video":
            self.cam_thread = SettingCameraThread(
                self.update_frame,
                self.get_current_roi,
                self.set_camera_size
            )
            self.cam_thread.start()
        else:
            self.cam_thread = None
            self.show_black()

        self.top.protocol("WM_DELETE_WINDOW", self.close)

    # ======================================================
    # Display Logic
    # ======================================================
    def set_camera_size(self, w, h):
        self.cam_w = w
        self.cam_h = h
        self.prepare_display_param()

    def prepare_display_param(self):
        self.scale = min(640 / self.cam_w, 480 / self.cam_h)
        self.disp_w = int(self.cam_w * self.scale)
        self.disp_h = int(self.cam_h * self.scale)
        self.offset_x = (640 - self.disp_w) // 2
        self.offset_y = (480 - self.disp_h) // 2

    def update_frame(self, frame):
        self.latest_frame = frame
        self.refresh_display()

    def refresh_display(self):
        canvas = get_black_frame()

        if self.latest_frame is not None and self.cam_w:
            resized = cv2.resize(self.latest_frame, (self.disp_w, self.disp_h))
            canvas[self.offset_y:self.offset_y + self.disp_h,
                   self.offset_x:self.offset_x + self.disp_w] = resized

        x, y, w, h = self.get_current_roi()
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 0, 255), 1)

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        self.imgtk = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.image_label.config(image=self.imgtk)

    def show_black(self):
        self.latest_frame = get_black_frame()
        self.cam_w, self.cam_h = 640, 480
        self.prepare_display_param()
        self.refresh_display()

    # ======================================================
    # Image Mode
    # ======================================================
    def load_image(self):
        from tkinter import filedialog
        path = filedialog.askopenfilename(filetypes=[("Image", "*.jpg *.png *.bmp")])
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            return
        h, w = img.shape[:2]
        self.latest_frame = img
        self.set_camera_size(w, h)
        self.refresh_display()

    # ======================================================
    # ROI Logic
    # ======================================================
    def get_current_roi(self):
        return (
            int(self.slider_x.get()),
            int(self.slider_y.get()),
            int(self.slider_w.get()),
            int(self.slider_h.get()),
        )

    def save_roi(self):
        if self.roi_group_total == 0:
            self.roi_group_total = int(self.txt_group_total.get())
            self.roi_total = int(self.txt_roi_total.get())

        dx, dy, dw, dh = self.get_current_roi()
        ix = int((dx - self.offset_x) / self.scale)
        iy = int((dy - self.offset_y) / self.scale)
        iw = int(dw / self.scale)
        ih = int(dh / self.scale)

        self.current_group_rois.append((ix, iy, iw, ih))
        self.current_roi_index += 1

        print(f"[Group {self.current_group_index+1}] ROI {self.current_roi_index}: {(ix, iy, iw, ih)}")

    def finish_group(self):
        if len(self.current_group_rois) != self.roi_total:
            print("ROI count not match")
            return

        self.roi_groups.append(self.current_group_rois)
        self.current_group_rois = []
        self.current_roi_index = 0
        self.current_group_index += 1

        print(f"Finish ROI Group {self.current_group_index}")

    def finish(self):
        config = configparser.ConfigParser()

        for gi, group in enumerate(self.roi_groups):
            section = f"Group_{gi+1}"
            config[section] = {}
            for ri, (x, y, w, h) in enumerate(group):
                config[section][f"roi{ri}"] = f"{x},{y},{w},{h}"

        with open("roi_config.ini", "w") as f:
            config.write(f)

        print("Saved roi_config.ini")
        self.close()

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