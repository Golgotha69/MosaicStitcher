"""Main window."""
import json
import os
import queue
import sys
import threading
import tkinter as tk
from dataclasses import asdict
from tkinter import filedialog, messagebox, ttk

import traceback

from .files import Options, find_jobs

LOG_FILE = os.path.join(os.path.expanduser("~"), "MosaicStitcher_error.log")


def _warm_up():
    """Import OpenCV/SciPy off the GUI thread: some of their DLLs initialise COM in
    multithreaded mode, which silently breaks Windows file dialogs on that thread."""
    try:
        from . import manual, pipeline  # noqa: F401
    except Exception:
        with open(LOG_FILE, "a", encoding="utf-8") as fh:
            fh.write(traceback.format_exc())


def _clean_path(p):
    return p.strip().strip('"').strip("'").strip()

APP_NAME = "Mosaic Stitcher"
CFG = os.path.join(os.path.expanduser("~"), ".mosaic_stitcher.json")

MODELS = {"Translation only (standard stage, recommended)": "translation",
          "Translation + rotation": "rigid"}
FLAT = {"Auto (6+ images)": "auto", "On": "on", "Off": "off"}
BLEND = {"Soft": 1.0, "Normal": 2.0, "Sharp (less ghosting)": 4.0}
BG = {"Auto": "auto", "Black": "black", "White": "white"}
FMT = {"TIFF (lossless, keeps 16-bit)": "tif", "PNG": "png", "JPEG": "jpg"}
SCALE = {"100 %": 1.0, "50 %": 0.5, "25 %": 0.25}
UNPLACED = {"Ask me to position them (recommended)": "ask",
            "Save them as separate mosaics": "separate",
            "Drop them": "drop"}


def _key(d, v):
    for k, x in d.items():
        if x == v:
            return k
    return next(iter(d))


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_NAME)
        self.geometry("820x720")
        self.minsize(700, 600)
        self.report_callback_exception = self._on_error
        threading.Thread(target=_warm_up, daemon=True).start()
        self.q = queue.Queue()
        self.worker = None
        self.stop_flag = False
        cfg = self._load_cfg()
        o = Options(**{k: v for k, v in cfg.get("options", {}).items() if k in Options.__dataclass_fields__})

        pad = dict(padx=8, pady=4)
        f = ttk.LabelFrame(self, text="Folders", padding=8)
        f.pack(fill="x", **pad)
        self.in_var = tk.StringVar(value=cfg.get("input", ""))
        self.out_var = tk.StringVar(value=cfg.get("output", ""))
        ttk.Label(f, text="Input folder (images, or one subfolder per mosaic):").grid(row=0, column=0, sticky="w")
        ttk.Entry(f, textvariable=self.in_var).grid(row=1, column=0, sticky="ew")
        ttk.Button(f, text="Browse…", command=self._browse_in).grid(row=1, column=1, padx=4)
        ttk.Label(f, text="Output folder (empty = <input>\\stitched):").grid(row=2, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(f, textvariable=self.out_var).grid(row=3, column=0, sticky="ew")
        ttk.Button(f, text="Browse…", command=self._browse_out).grid(row=3, column=1, padx=4)
        self.jobs_lbl = ttk.Label(f, text="", foreground="#555")
        self.jobs_lbl.grid(row=4, column=0, sticky="w", pady=(4, 0))
        f.columnconfigure(0, weight=1)
        self.in_var.trace_add("write", lambda *a: self._scan())

        g = ttk.LabelFrame(self, text="Options", padding=8)
        g.pack(fill="x", **pad)
        self.vars = {}

        def combo(row, col, label, mapping, value, name):
            ttk.Label(g, text=label).grid(row=row, column=col, sticky="w", padx=(0, 6), pady=2)
            v = tk.StringVar(value=_key(mapping, value))
            cb = ttk.Combobox(g, textvariable=v, values=list(mapping), state="readonly", width=34)
            cb.grid(row=row, column=col + 1, sticky="w", pady=2)
            self.vars[name] = (v, mapping)

        combo(0, 0, "Motion model", MODELS, o.model, "model")
        combo(1, 0, "Vignetting correction", FLAT, o.flatfield, "flatfield")
        combo(2, 0, "Blending", BLEND, o.blend_power, "blend_power")
        combo(3, 0, "Background", BG, o.background, "background")
        combo(4, 0, "Output format", FMT, o.out_format, "out_format")
        combo(5, 0, "Output size", SCALE, o.out_scale, "out_scale")
        combo(6, 0, "Tiles that can't be placed", UNPLACED, o.unplaced, "unplaced")
        self.gain_var = tk.BooleanVar(value=o.gain)
        ttk.Checkbutton(g, text="Equalise exposure between tiles", variable=self.gain_var).grid(
            row=7, column=0, columnspan=2, sticky="w", pady=2)
        self.prev_var = tk.BooleanVar(value=o.save_preview)
        ttk.Checkbutton(g, text="Also save a small JPEG preview", variable=self.prev_var).grid(
            row=8, column=0, columnspan=2, sticky="w")
        adv = ttk.Frame(g)
        adv.grid(row=9, column=0, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Label(adv, text="Matching resolution (px):").pack(side="left")
        self.work_var = tk.IntVar(value=o.work_px)
        ttk.Spinbox(adv, from_=600, to=4000, increment=200, textvariable=self.work_var, width=6).pack(side="left", padx=4)
        ttk.Label(adv, text="  Min. matches per overlap:").pack(side="left")
        self.inl_var = tk.IntVar(value=o.min_inliers)
        ttk.Spinbox(adv, from_=4, to=50, textvariable=self.inl_var, width=4).pack(side="left", padx=4)

        b = ttk.Frame(self, padding=(8, 2))
        b.pack(fill="x")
        self.run_btn = ttk.Button(b, text="Stitch", command=self._run)
        self.run_btn.pack(side="left")
        self.stop_btn = ttk.Button(b, text="Stop", command=self._stop, state="disabled")
        self.stop_btn.pack(side="left", padx=6)
        self.open_btn = ttk.Button(b, text="Open output folder", command=self._open_out)
        self.open_btn.pack(side="right")
        self.prog = ttk.Progressbar(self, maximum=1000)
        self.prog.pack(fill="x", padx=8, pady=(2, 0))
        self.status = ttk.Label(self, text="Ready", foreground="#555")
        self.status.pack(fill="x", padx=8)

        lf = ttk.Frame(self)
        lf.pack(fill="both", expand=True, padx=8, pady=(4, 8))
        self.log = tk.Text(lf, height=12, wrap="word", font=("Consolas", 9))
        sb = ttk.Scrollbar(lf, command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        self.log.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self._scan()
        self.after(100, self._poll)
        self.protocol("WM_DELETE_WINDOW", self._quit)

    # ---------------------------------------------------------------- helpers
    def _load_cfg(self):
        try:
            with open(CFG, encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            return {}

    def _collect_options(self):
        kw = {name: m[v.get()] for name, (v, m) in self.vars.items()}
        return Options(gain=self.gain_var.get(), save_preview=self.prev_var.get(),
                       work_px=int(self.work_var.get()), min_inliers=int(self.inl_var.get()),
                       output_dir=_clean_path(self.out_var.get()), **kw)

    def _save_cfg(self, opts):
        try:
            with open(CFG, "w", encoding="utf-8") as fh:
                json.dump({"input": self.in_var.get(), "output": self.out_var.get(), "options": asdict(opts)}, fh)
        except Exception:
            pass

    def _ask_dir(self, title, current):
        start = _clean_path(current)
        if not os.path.isdir(start):
            start = os.path.expanduser("~")
        self.lift()
        self.focus_force()
        return filedialog.askdirectory(parent=self, title=title, initialdir=start, mustexist=False)

    def _browse_in(self):
        d = self._ask_dir("Choose the input folder", self.in_var.get())
        if d:
            self.in_var.set(os.path.normpath(d))

    def _browse_out(self):
        d = self._ask_dir("Choose the output folder", self.out_var.get() or self.in_var.get())
        if d:
            self.out_var.set(os.path.normpath(d))

    def _on_error(self, exc, val, tb):
        txt = "".join(traceback.format_exception(exc, val, tb))
        try:
            with open(LOG_FILE, "a", encoding="utf-8") as fh:
                fh.write(txt + "\n")
        except Exception:
            pass
        messagebox.showerror(APP_NAME, f"{val}\n\nDetails saved to:\n{LOG_FILE}")

    def _scan(self):
        d = _clean_path(self.in_var.get())
        if not d or not os.path.isdir(d):
            self.jobs_lbl.config(text="Tip: you can also paste a folder path here." if d else "")
            return
        try:
            jobs = find_jobs(d, _clean_path(self.out_var.get()) or None)
            names = ", ".join(os.path.basename(os.path.normpath(j)) for j in jobs[:6])
            more = " …" if len(jobs) > 6 else ""
            self.jobs_lbl.config(text=f"{len(jobs)} image set(s) found: {names}{more}")
        except Exception as ex:
            self.jobs_lbl.config(text=str(ex))

    def _open_out(self):
        d = _clean_path(self.out_var.get()) or os.path.join(_clean_path(self.in_var.get()), "stitched")
        if os.path.isdir(d):
            if sys.platform.startswith("win"):
                os.startfile(d)
            elif sys.platform == "darwin":
                os.system(f'open "{d}"')
            else:
                os.system(f'xdg-open "{d}"')

    # ------------------------------------------------------------- worker I/O
    def _log(self, msg):
        self.q.put(("log", msg))

    def _progress(self, f, name=""):
        self.q.put(("prog", (f, name)))

    def _manual(self, req):
        ev = threading.Event()
        holder = {}
        self.q.put(("manual", (req, ev, holder)))
        ev.wait()
        return holder.get("result")

    def _poll(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "log":
                    self.log.insert("end", payload + "\n")
                    self.log.see("end")
                elif kind == "prog":
                    f, name = payload
                    self.prog["value"] = int(f * 1000)
                    if name:
                        self.status.config(text=f"Working on: {name}")
                elif kind == "manual":
                    req, ev, holder = payload
                    self.status.config(text=f"Waiting for you: place missing tiles of {req.folder_name}")
                    try:
                        from .manual import ask_placement
                        holder["result"] = ask_placement(self, req)
                    finally:
                        ev.set()
                elif kind == "done":
                    self._finished(payload)
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def _run(self):
        d = _clean_path(self.in_var.get())
        if not os.path.isdir(d):
            messagebox.showerror(APP_NAME, "Please choose an existing input folder.")
            return
        opts = self._collect_options()
        self._save_cfg(opts)
        self.log.delete("1.0", "end")
        self.stop_flag = False
        self.run_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.prog["value"] = 0

        def work():
            try:
                from .pipeline import run_batch
                res = run_batch(d, opts, self._log, self._progress, self._manual, lambda: self.stop_flag)
            except Exception as ex:
                self._log(traceback.format_exc())
                res = [{"folder": "?", "status": f"error: {ex}"}]
            self.q.put(("done", res))

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def _stop(self):
        self.stop_flag = True
        self.status.config(text="Stopping…")

    def _finished(self, res):
        self.run_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        ok = sum(1 for r in res if str(r.get("status", "")).startswith("ok"))
        self.status.config(text=f"Finished: {ok}/{len(res)} mosaic(s) created")
        self.prog["value"] = 1000

    def _quit(self):
        self.stop_flag = True
        self.destroy()


def main():
    app = App()
    app.mainloop()
