"""One bounded Tk photo viewer; authorized copies are closed after each draw."""

import tkinter as tk
from tkinter import ttk

from PIL import ImageTk


class EvidenceViewer:
    def __init__(self, parent, *, on_close=None, on_error=None):
        self._closed = False
        self._photo = self._fetch = None
        self._on_close, self._on_error = on_close, on_error
        self._mode = "fit"
        self.window = tk.Toplevel(parent)
        try:
            self._build()
        except BaseException:
            self.close()
            raise

    def _build(self):
        self.window.title("本次照片依据 · 本地预览")
        self.window.geometry("800x650")
        self.window.minsize(400, 350)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.window.bind("<Destroy>", self._destroyed, add="+")
        self.description = ttk.Label(self.window, wraplength=750, padding=8)
        self.description.pack(fill="x")
        controls = ttk.Frame(self.window, padding=6)
        controls.pack(fill="x")
        ttk.Button(controls, text="适应窗口", command=self.fit).pack(side="left")
        ttk.Button(controls, text="预览实际像素 1:1", command=self.actual_size).pack(side="left", padx=6)
        ttk.Button(controls, text="关闭", command=self.close).pack(side="right")
        body = ttk.Frame(self.window)
        body.pack(fill="both", expand=True)
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(body, highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        xbar = ttk.Scrollbar(body, orient="horizontal", command=self.canvas.xview)
        ybar = ttk.Scrollbar(body, orient="vertical", command=self.canvas.yview)
        xbar.grid(row=1, column=0, sticky="ew")
        ybar.grid(row=0, column=1, sticky="ns")
        self.canvas.configure(xscrollcommand=xbar.set, yscrollcommand=ybar.set)
        self.canvas.bind("<Configure>", lambda e: self._mode == "fit" and self._render())
        self.canvas.bind("<ButtonPress-1>", lambda e: self.canvas.scan_mark(e.x, e.y))
        self.canvas.bind("<B1-Motion>", lambda e: self.canvas.scan_dragto(e.x, e.y, gain=1))

    def show(self, fetch_image, description):
        if self._closed:
            return
        self._fetch = fetch_image
        self.description.configure(text=description)
        self.window.title("本次照片依据 · " + description.split("；", 1)[0])
        self._render()

    def fit(self):
        self._mode = "fit"
        self._render()

    def actual_size(self):
        self._mode = "actual"
        self._render()

    def _render(self):
        if self._closed or self._fetch is None:
            return
        image = None
        try:
            image = self._fetch()
            image.thumbnail((2048, 2048))
            if self._mode == "fit":
                image.thumbnail((max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())))
            self.canvas.delete("all")
            self._photo = None
            self._photo = ImageTk.PhotoImage(image, master=self.window)
            self.canvas.create_image(0, 0, anchor="nw", image=self._photo)
            self.canvas.configure(scrollregion=(0, 0, image.width, image.height))
            self.canvas.xview_moveto(0)
            self.canvas.yview_moveto(0)
        except Exception:
            failed = self._on_error
            self.close()
            if failed is not None:
                failed()
        finally:
            if image is not None:
                image.close()

    def _destroyed(self, event):
        if event.widget is self.window:
            self._release()

    def _release(self):
        if self._closed:
            return
        self._closed = True
        callback = self._on_close
        self._photo = self._fetch = self._on_close = self._on_error = None
        if callback is not None:
            callback()

    def close(self):
        if not self._closed:
            self._release()
            try:
                self.window.destroy()
            except tk.TclError:
                pass
