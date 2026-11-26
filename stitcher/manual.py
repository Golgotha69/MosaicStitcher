"""Manual placement dialog: drag tiles the automatic pass could not place to their rough position.

The software then searches precisely around that position (guided matching), so the
user only needs to be approximately right."""
import base64
import sys
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np

from .registration import apply


def _photo(rgba):
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    return tk.PhotoImage(data=base64.b64encode(buf.tobytes()))


class ManualPlacementDialog(tk.Toplevel):
    def __init__(self, master, req):
        super().__init__(master)
        self.req = req
        self.result = {"action": "place", "offsets": {}}
        self.title(f"Place the missing tiles - {req.folder_name}")
        self.geometry("1250x850")
        self.transient(master)

        n_groups = len(req.groups)
        # bounding boxes of every group in its own frame (full-res px)
        self.gbox = []
        for g in req.groups:
            pts = []
            for k in g:
                w, h = req.sizes[k]
                c = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
                pts.append(apply(req.T[k], c))
            pts = np.vstack(pts)
            self.gbox.append((pts.min(0), pts.max(0)))
        # current top-left position of each group in the main frame
        self.pos = {0: self.gbox[0][0].copy()}
        mx = self.gbox[0][1]
        y = self.gbox[0][0][1]
        tw = max(req.sizes[0])
        for gi in range(1, n_groups):
            self.pos[gi] = np.array([mx[0] + 0.3 * tw, y])
            y += (self.gbox[gi][1][1] - self.gbox[gi][0][1]) + 0.15 * tw
        self.excluded = set()
        self.moved = set()
        self.selected = None

        allmin = np.min([self.pos[g] for g in self.pos], axis=0)
        allmax = np.max([self.pos[g] + (self.gbox[g][1] - self.gbox[g][0]) for g in self.pos], axis=0)
        ext = allmax - allmin
        self.ds = float(min(0.5, 1150.0 / ext[0], 650.0 / ext[1]))  # display px per full-res px
        self._build_ui()
        self._render_all()
        self.update_idletasks()
        bb = self.cv.bbox("all")
        if bb:
            sr = [float(v) for v in str(self.cv.cget("scrollregion")).split()]
            self.cv.xview_moveto((bb[0] - 20 - sr[0]) / (sr[2] - sr[0]))
            self.cv.yview_moveto((bb[1] - 20 - sr[1]) / (sr[3] - sr[1]))
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.grab_set()
        self.focus_set()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        top = ttk.Frame(self, padding=6)
        top.pack(fill="x")
        msg = ("Some tiles could not be placed automatically (shown semi-transparent on the right).\n"
               "Drag each one roughly where it belongs over the main mosaic — approximate is fine, the software "
               "will snap it precisely. Tiles left where they are, or right-clicked, are excluded.\n"
               "Arrow keys nudge the selected tile; mouse wheel zooms.")
        ttk.Label(top, text=msg, justify="left").pack(side="left")
        bar = ttk.Frame(self, padding=(6, 0, 6, 6))
        bar.pack(fill="x")
        ttk.Button(bar, text="Zoom +", command=lambda: self._zoom(1.25)).pack(side="left")
        ttk.Button(bar, text="Zoom −", command=lambda: self._zoom(0.8)).pack(side="left", padx=4)
        ttk.Button(bar, text="Skip this folder", command=self._skip).pack(side="right")
        ttk.Button(bar, text="Done – snap & finish", command=self._done).pack(side="right", padx=4)

        frm = ttk.Frame(self)
        frm.pack(fill="both", expand=True)
        self.cv = tk.Canvas(frm, bg="#3a3a3a", highlightthickness=0)
        xs = ttk.Scrollbar(frm, orient="horizontal", command=self.cv.xview)
        ys = ttk.Scrollbar(frm, orient="vertical", command=self.cv.yview)
        self.cv.configure(xscrollcommand=xs.set, yscrollcommand=ys.set)
        self.cv.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        frm.rowconfigure(0, weight=1)
        frm.columnconfigure(0, weight=1)
        self.cv.bind("<ButtonPress-1>", self._press)
        self.cv.bind("<B1-Motion>", self._drag)
        self.cv.bind("<ButtonRelease-1>", self._release)
        # right-click: Button-3 on Windows/Linux, Button-2 (or Ctrl+click) on macOS
        self.cv.bind("<Button-3>", self._toggle_exclude)
        if sys.platform == "darwin":
            self.cv.bind("<Button-2>", self._toggle_exclude)
            self.cv.bind("<Control-Button-1>", self._toggle_exclude)
        self.cv.bind("<MouseWheel>", lambda e: self._zoom(1.15 if e.delta > 0 else 0.87))
        self.cv.bind("<Button-4>", lambda e: self._zoom(1.15))
        self.cv.bind("<Button-5>", lambda e: self._zoom(0.87))
        for key, d in (("<Left>", (-1, 0)), ("<Right>", (1, 0)), ("<Up>", (0, -1)), ("<Down>", (0, 1))):
            self.bind(key, lambda e, d=d: self._nudge(*d))

    # -------------------------------------------------------------- render
    def _group_image(self, gi):
        req = self.req
        mn, mx = self.gbox[gi]
        W = max(2, int(np.ceil((mx[0] - mn[0]) * self.ds)))
        H = max(2, int(np.ceil((mx[1] - mn[1]) * self.ds)))
        canvas = np.zeros((H, W, 4), np.uint8)
        D = np.array([[self.ds, 0, -mn[0] * self.ds], [0, self.ds, -mn[1] * self.ds], [0, 0, 1]])
        U = np.diag([1 / req.thumb_scale, 1 / req.thumb_scale, 1])
        alpha = 255 if gi == 0 else 175
        for k in req.groups[gi]:
            th = req.thumbs[k]
            M = (D @ req.T[k] @ U)[:2]
            rgb = cv2.warpAffine(th, M, (W, H), flags=cv2.INTER_AREA if self.ds < req.thumb_scale else cv2.INTER_LINEAR)
            m = cv2.warpAffine(np.full(th.shape[:2], 255, np.uint8), M, (W, H), flags=cv2.INTER_NEAREST)
            sel = m > 0
            canvas[sel, :3] = rgb[sel]
            canvas[sel, 3] = alpha
        if gi != 0:
            cv2.rectangle(canvas, (0, 0), (W - 1, H - 1), (255, 200, 0, 255), 2)
        return canvas

    def _render_all(self):
        self.cv.delete("all")
        self.photos = {}
        for gi in range(len(self.req.groups)):
            self.photos[gi] = _photo(self._group_image(gi))
            x, y = self.pos[gi] * self.ds
            tag = f"g{gi}"
            self.cv.create_image(x, y, image=self.photos[gi], anchor="nw", tags=(tag, "group"))
            if gi != 0:
                names = ", ".join(self.req.names[k] for k in self.req.groups[gi][:3])
                if len(self.req.groups[gi]) > 3:
                    names += " …"
                self.cv.create_text(x + 4, y + 4, text=names, anchor="nw", fill="#ffd34d",
                                    font=("Segoe UI", 9, "bold"), tags=(tag, f"lbl{gi}"))
                if gi in self.excluded:
                    self._draw_excluded(gi)
        self.cv.tag_raise("group")
        for gi in range(1, len(self.req.groups)):
            self.cv.tag_raise(f"g{gi}")
        self._update_scroll()

    def _draw_excluded(self, gi):
        x, y = self.pos[gi] * self.ds
        mn, mx = self.gbox[gi]
        w, h = (mx - mn) * self.ds
        tag = f"g{gi}"
        self.cv.create_line(x, y, x + w, y + h, fill="red", width=3, tags=(tag, f"x{gi}"))
        self.cv.create_line(x + w, y, x, y + h, fill="red", width=3, tags=(tag, f"x{gi}"))
        self.cv.create_text(x + w / 2, y + h / 2, text="EXCLUDED", fill="red",
                            font=("Segoe UI", 14, "bold"), tags=(tag, f"x{gi}"))

    def _update_scroll(self):
        bb = self.cv.bbox("all")
        if bb:
            self.cv.configure(scrollregion=(bb[0] - 400, bb[1] - 400, bb[2] + 400, bb[3] + 400))

    def _zoom(self, f):
        self.ds = float(np.clip(self.ds * f, 0.02, 2.0))
        self._render_all()

    # ------------------------------------------------------------- events
    def _group_at(self, event):
        x, y = self.cv.canvasx(event.x), self.cv.canvasy(event.y)
        for item in reversed(self.cv.find_overlapping(x, y, x, y)):
            for t in self.cv.gettags(item):
                if t.startswith("g") and t[1:].isdigit() and t != "g0":
                    return int(t[1:])
        return None

    def _press(self, e):
        gi = self._group_at(e)
        self.selected = gi
        self.last = (self.cv.canvasx(e.x), self.cv.canvasy(e.y))
        if gi is not None:
            self.cv.tag_raise(f"g{gi}")

    def _drag(self, e):
        if self.selected is None:
            return
        x, y = self.cv.canvasx(e.x), self.cv.canvasy(e.y)
        dx, dy = x - self.last[0], y - self.last[1]
        self.cv.move(f"g{self.selected}", dx, dy)
        self.pos[self.selected] += np.array([dx, dy]) / self.ds
        self.moved.add(self.selected)
        self.last = (x, y)

    def _release(self, e):
        self._update_scroll()

    def _nudge(self, dx, dy):
        if self.selected is None:
            return
        self.cv.move(f"g{self.selected}", dx, dy)
        self.pos[self.selected] += np.array([dx, dy]) / self.ds
        self.moved.add(self.selected)

    def _toggle_exclude(self, e):
        gi = self._group_at(e)
        if gi is None:
            return
        if gi in self.excluded:
            self.excluded.discard(gi)
            self.cv.delete(f"x{gi}")
        else:
            self.excluded.add(gi)
            self._draw_excluded(gi)

    # ------------------------------------------------------------- results
    def _offsets(self, only_moved):
        off = {}
        for gi in range(1, len(self.req.groups)):
            if gi in self.excluded or (only_moved and gi not in self.moved):
                off[gi] = None
            else:
                d = self.pos[gi] - self.gbox[gi][0]
                off[gi] = (float(d[0]), float(d[1]))
        return off

    def _done(self):
        self.result = {"action": "place", "offsets": self._offsets(only_moved=True)}
        self.destroy()

    def _skip(self):
        self.result = {"action": "skip_folder"}
        self.destroy()

    def _close(self):
        self.result = {"action": "place", "offsets": {gi: None for gi in range(1, len(self.req.groups))}}
        self.destroy()


def ask_placement(master, req):
    dlg = ManualPlacementDialog(master, req)
    master.wait_window(dlg)
    return dlg.result
