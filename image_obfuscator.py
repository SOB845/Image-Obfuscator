"""
Image Obfuscator (Tkinter)

XORs the pixel data of one or more images with a pseudo-random byte stream
derived from a keyword. XOR is symmetric, so running an obfuscated image
through the app again with the same keyword restores the original.

Output is always PNG (lossless), which is required for the round trip to work.

Requires: Python 3.7+ and Pillow  (pip install pillow)
"""

import os
import time
import queue
import random
import secrets
import threading
import tkinter as tk
import numpy as np
import matplotlib.pyplot as plt
from tkinter import filedialog, messagebox, ttk

from PIL import Image

CHUNK_SIZE = 1024 * 1024  # bytes processed per progress step
FILETYPES = [
    ("Images", "*.png *.jpg *.jpeg *.bmp *.gif *.tif *.tiff *.webp"),
    ("All files", "*.*"),
]


# --------------------------------------------------------------------------
# Core logic
# --------------------------------------------------------------------------
def _has_alpha(img: Image.Image) -> bool:
    return img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info


def _target_mode(img: Image.Image) -> str:
    return "RGBA" if _has_alpha(img) else "RGB"


def estimate_bytes(path: str) -> int:
    """Number of pixel bytes that will be XORed for this file."""
    with Image.open(path) as img:
        w, h = img.size
        return w * h * (4 if _has_alpha(img) else 3)


def xor_image(path: str, keyword: str, out_path: str, on_progress) -> None:
    """XOR the image's pixel bytes with a keyword-seeded stream and save as PNG."""
    with Image.open(path) as img:
        mode = _target_mode(img)
        img = img.convert(mode)
        size = img.size
        data = img.tobytes()

    # Fresh RNG per image, so every image gets the same keystream start
    # (this is what makes the operation reversible with the same keyword).
    rng = random.Random(keyword)
    out = bytearray(len(data))

    for start in range(0, len(data), CHUNK_SIZE):
        chunk = data[start:start + CHUNK_SIZE]
        n = len(chunk)
        key = rng.getrandbits(8 * n)  # works on Python 3.7 (randbytes needs 3.9+)
        xored = int.from_bytes(chunk, "big") ^ key
        out[start:start + n] = xored.to_bytes(n, "big")
        on_progress(n)

    Image.frombytes(mode, size, bytes(out)).save(out_path, format="PNG")


def xor_image_numpy(path: str, keyword: str, out_path = None, on_progress = None) -> np.ndarray:
    """XOR the image's pixel bytes with a keyword-seeded stream and save as PNG."""
    with Image.open(path) as img:
        mode = _target_mode(img)
        img = img.convert(mode)
        size = img.size
        data = img.tobytes()

    # Fresh RNG per image, so every image gets the same keystream start
    # (this is what makes the operation reversible with the same keyword).
    rng = random.Random(keyword)
    out = bytearray(len(data))

    for start in range(0, len(data), CHUNK_SIZE):
        chunk = data[start:start + CHUNK_SIZE]
        n = len(chunk)
        key = rng.getrandbits(8 * n)  # works on Python 3.7 (randbytes needs 3.9+)
        xored = int.from_bytes(chunk, "big") ^ key
        out[start:start + n] = xored.to_bytes(n, "big")
        if on_progress:
            on_progress(n)

    xored_img = Image.frombytes(mode, size, bytes(out))
    return np.array(xored_img)


def random_output_path(directory: str, used: set) -> str:
    while True:
        name = secrets.token_hex(8) + ".png"
        full = os.path.join(directory, name)
        if name not in used and not os.path.exists(full):
            used.add(name)
            return full


# --------------------------------------------------------------------------
# GUI
# --------------------------------------------------------------------------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Image Obfuscator")
        self.geometry("560x460")
        self.minsize(480, 400)

        self.files = []
        self.msgs = queue.Queue()
        self.worker = None

        self._build_ui()

    # ---- UI construction ----
    def _build_ui(self):
        pad = {"padx": 10, "pady": 5}
        root = ttk.Frame(self, padding=8)
        root.pack(fill="both", expand=True)

        # Keyword
        kw_frame = ttk.Frame(root)
        kw_frame.pack(fill="x", **pad)
        ttk.Label(kw_frame, text="Keyword:").pack(side="left")
        self.keyword_var = tk.StringVar()
        self.keyword_entry = ttk.Entry(kw_frame, textvariable=self.keyword_var, show="•")
        self.keyword_entry.pack(side="left", fill="x", expand=True, padx=(8, 8))
        self.show_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            kw_frame, text="Show", variable=self.show_var, command=self._toggle_show
        ).pack(side="left")

        # File list
        list_frame = ttk.LabelFrame(root, text="Images")
        list_frame.pack(fill="both", expand=True, **pad)

        inner = ttk.Frame(list_frame)
        inner.pack(fill="both", expand=True, padx=6, pady=6)
        self.listbox = tk.Listbox(inner, selectmode="extended", activestyle="none")
        scroll = ttk.Scrollbar(inner, orient="vertical", command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=scroll.set)
        self.listbox.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        btns = ttk.Frame(list_frame)
        btns.pack(fill="x", padx=6, pady=(0, 6))
        ttk.Button(btns, text="Add images…", command=self.add_files).pack(side="left")
        ttk.Button(btns, text="Remove selected", command=self.remove_selected).pack(side="left", padx=6)
        ttk.Button(btns, text="Clear", command=self.clear_files).pack(side="left")


        # Run + progress
        self.run_btn = ttk.Button(root, text="Obfuscate / Restore", command=self.start)
        self.run_btn.pack(fill="x", **pad)

        self.show_btn = ttk.Button(root, text="Show image", command = self.show_img)    # Newly Added Functionality
        self.show_btn.pack(fill="x", **pad)

        self.progress = ttk.Progressbar(root, mode="determinate", maximum=100)
        self.progress.pack(fill="x", **pad)

        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(root, textvariable=self.status_var, anchor="w").pack(fill="x", **pad)

    def _toggle_show(self):
        self.keyword_entry.configure(show="" if self.show_var.get() else "•")

    # ---- File list handling ----
    def add_files(self):
        paths = filedialog.askopenfilenames(title="Select images", filetypes=FILETYPES)
        for p in paths:
            if p not in self.files:
                self.files.append(p)
                self.listbox.insert("end", p)

    def remove_selected(self):
        for idx in reversed(self.listbox.curselection()):
            self.listbox.delete(idx)
            del self.files[idx]

    def clear_files(self):
        self.listbox.delete(0, "end")
        self.files.clear()

    def show_img(self):

        KeyWord = self.keyword_var.get()

        if not KeyWord:
            messagebox.showwarning("Missing keyword", "Please enter a keyword.")
            return

        if not self.files:
            messagebox.showwarning("No images", "Please add at least one image.")
            return

        for p in self.files:
            # The following commented block couldn't show image in any order
            # Only the first would pop-up and the rest would appear after GUI was closed
            '''
            fig, ax = plt.subplots()
            plt.imshow(xor_image_numpy(p, KeyWord))
            ax.axis("off")
            plt.show()
            plt.close(fig)
            #plt.show(block = False)
            #plt.pause(0.5)
            #time.sleep(1)
            '''
            fig, ax = plt.subplots()
            ax.imshow(xor_image_numpy(p, KeyWord))
            ax.axis("off")
            ax.set_title("Press any key / close window to continue")
            waiting = {"done": False}
            fig.canvas.mpl_connect("key_press_event", lambda e: waiting.update(done=True))
            fig.canvas.mpl_connect("close_event",     lambda e: waiting.update(done=True))
            while not waiting["done"] and plt.fignum_exists(fig.number):
                plt.pause(0.1)
            plt.close(fig)


    # ---- Run ----
    def start(self):
        if self.worker and self.worker.is_alive():
            return

        keyword = self.keyword_var.get()
        if not keyword:
            messagebox.showwarning("Missing keyword", "Please enter a keyword.")
            return
        if not self.files:
            messagebox.showwarning("No images", "Please add at least one image.")
            return


        # Decide output destinations up front (dialogs must run on the main thread)
        jobs = []
        if len(self.files) == 1:
            src = self.files[0]
            default = os.path.splitext(os.path.basename(src))[0] + "_xor.png"
            out = filedialog.asksaveasfilename(
                title="Save result as",
                initialfile=default,
                defaultextension=".png",
                filetypes=[("PNG image", "*.png")],
            )
            if not out:
                return
            if not out.lower().endswith(".png"):
                out += ".png"
            jobs.append((src, out))
        else:
            folder = filedialog.askdirectory(title="Choose destination folder")
            if not folder:
                return
            used = set()
            for src in self.files:
                jobs.append((src, random_output_path(folder, used)))

        # Estimate total work for the progress bar
        try:
            total = sum(estimate_bytes(src) for src, _ in jobs)
        except Exception as e:
            messagebox.showerror("Error", f"Could not read an image:\n{e}")
            return

        self.run_btn.state(["disabled"])
        self.progress.configure(value=0, maximum=max(total, 1))
        self.status_var.set("Working…")

        self.worker = threading.Thread(
            target=self._work, args=(jobs, keyword), daemon=True
        )
        self.worker.start()
        self.after(50, self._poll)

    def _work(self, jobs, keyword):
        done, errors = 0, []
        for i, (src, out) in enumerate(jobs, 1):
            self.msgs.put(("status", f"Processing {i}/{len(jobs)}: {os.path.basename(src)}"))
            try:
                xor_image(src, keyword, out, lambda n: self.msgs.put(("step", n)))
                done += 1
            except Exception as e:
                errors.append(f"{os.path.basename(src)}: {e}")
        self.msgs.put(("finished", (done, errors)))

    def _poll(self):
        finished = None
        try:
            while True:
                kind, val = self.msgs.get_nowait()
                if kind == "step":
                    self.progress.step(val)
                elif kind == "status":
                    self.status_var.set(val)
                elif kind == "finished":
                    finished = val
        except queue.Empty:
            pass

        if finished is None:
            self.after(50, self._poll)
            return

        done, errors = finished
        self.run_btn.state(["!disabled"])
        self.progress.configure(value=self.progress["maximum"] if not errors else self.progress["value"])
        self.status_var.set(f"Done. {done} file(s) saved." + (f" {len(errors)} failed." if errors else ""))
        if errors:
            messagebox.showerror("Some files failed", "\n".join(errors))
        else:
            messagebox.showinfo("Done", f"{done} file(s) processed successfully.")


if __name__ == "__main__":
    App().mainloop()
