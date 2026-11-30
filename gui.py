import os

# Hindre OpenBLAS/MKL tråd-synkronisering på små matriser (gir 3–5x høyere fart)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import threading
import time
from collections import OrderedDict
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from codec import EncodeCancelled, compress_image
from constants import ALL_BLOCK_SIZES
from predictors import warmup_predictor_cache
from test_images import clean_file_path, list_sibling_images, load_image
from visualize import (
    build_comparison_fig,
    build_prediction_and_size_breakdown_fig,
    build_rd_curves_fig,
    build_visual_quadtree_intra_fig,
    save_all_figures,
)

_BS_DISPLAY_TO_INT = {f"{n}×{n}": n for n in ALL_BLOCK_SIZES}


class QuadtreeIntraGUI(tk.Tk):
    """
    Raskt, progressivt GUI for Kvadtre-JPEG (4x4–32x32) med og uten intra-prediksjon.
    - Steg 1 (~0.2–0.5 s): Viser Baseline vs. Kvadtre uten/med Intra umiddelbart.
    - Steg 2 (bakgrunn): Fyller inn alle 10 parede blokk-konfigurasjoner.
    - Steg 3 (on-demand): Beregner RD-kurve når fanen åpnes eller Auto-RD er aktivert.
    - LRU-cache + ◀ Forrige / Neste ▶ for umiddelbart bildebytte i mappe.
    """

    def __init__(
        self,
        initial_image: str | None = None,
        initial_quality: int = 50,
        initial_min_bs: int = 4,
        initial_max_bs: int = 32,
    ):
        super().__init__()
        self.title("Kvadtre-JPEG — Rask Sammenligning Med og Uten Intra-prediksjon (4×4–32×32)")
        self.geometry("1220x750")
        self.minsize(980, 640)

        self.image_path: str | None = clean_file_path(initial_image) if initial_image else None
        self.folder_images: list[str] = list_sibling_images(self.image_path) if self.image_path else []
        self.current_figs: dict = {}
        self.canvas_widgets: dict[str, tuple[FigureCanvasTkAgg, NavigationToolbar2Tk]] = {}
        self._cancel_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._run_id = 0

        # LRU-cache for beregnede resultater -> 0 ms når man blar tilbake til et bilde!
        self._result_cache: OrderedDict[tuple, dict] = OrderedDict()
        self._max_result_cache = 12
        self._active_cache_key: tuple | None = None
        self._active_state: dict | None = None
        self._rd_computing = False
        self._debounce_job: str | None = None

        self.quality_var = tk.IntVar(value=int(initial_quality))
        self.max_size_var = tk.IntVar(value=384)
        self.min_bs_str = tk.StringVar(value=f"{initial_min_bs}×{initial_min_bs}")
        self.max_bs_str = tk.StringVar(value=f"{initial_max_bs}×{initial_max_bs}")
        self.auto_rd_var = tk.BooleanVar(value=False)
        self.path_entry_var = tk.StringVar(value=self.image_path or "")
        self.status_var = tk.StringVar(value="Forbereder transformtabeller...")

        self._build_layout()
        self._update_nav_buttons()

        # Piltaster for umiddelbart bildebytte i mappe (når filstifeltet ikke har fokus)
        self.bind("<Left>", self._on_key_prev)
        self.bind("<Right>", self._on_key_next)

        # Forvarm prediksjonsmatriser i bakgrunnen og start første analyse
        self.after(40, self._startup_and_run)

    def _startup_and_run(self):
        warmup_predictor_cache()
        self.start_analysis()

    def _build_layout(self):
        # --- Rad 1: Filopplasting, hurtignavigasjon i mappe og filstifelt ---
        file_bar = ttk.Frame(self, padding=(10, 8, 10, 4))
        file_bar.pack(side=tk.TOP, fill=tk.X)

        self.btn_upload = ttk.Button(file_bar, text="Last opp bilde...", command=self._choose_image)
        self.btn_upload.pack(side=tk.LEFT, padx=(0, 4))

        self.btn_prev = ttk.Button(file_bar, text="◀ Forrige", width=9, command=self._prev_image, state=tk.DISABLED)
        self.btn_prev.pack(side=tk.LEFT, padx=(0, 3))

        self.btn_next = ttk.Button(file_bar, text="Neste ▶", width=9, command=self._next_image, state=tk.DISABLED)
        self.btn_next.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_synth = ttk.Button(file_bar, text="Syntetisk", command=self._use_synthetic)
        self.btn_synth.pack(side=tk.LEFT, padx=(0, 8))

        ttk.Label(file_bar, text="Bildefil:").pack(side=tk.LEFT, padx=(0, 4))
        self.entry_path = ttk.Entry(file_bar, textvariable=self.path_entry_var)
        self.entry_path.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
        self.entry_path.bind("<Return>", lambda _e: self._load_from_entry())

        self.btn_load_path = ttk.Button(file_bar, text="Åpne", width=6, command=self._load_from_entry)
        self.btn_load_path.pack(side=tk.LEFT, padx=(0, 8))

        ttk.Label(file_bar, text="Maks px:").pack(side=tk.LEFT, padx=(2, 4))
        self.size_combo = ttk.Combobox(
            file_bar,
            values=[256, 384, 512, 768],
            width=5,
            state="readonly",
            textvariable=self.max_size_var,
        )
        self.size_combo.pack(side=tk.LEFT)
        self.size_combo.bind("<<ComboboxSelected>>", lambda _e: self.start_analysis())

        # --- Rad 2: Minste/største blokk, kvalitet og kjøreknapper ---
        ctrl = ttk.Frame(self, padding=(10, 2, 10, 6))
        ctrl.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(ctrl, text="Min blokk:").pack(side=tk.LEFT)
        self.min_bs_combo = ttk.Combobox(
            ctrl,
            values=list(_BS_DISPLAY_TO_INT.keys()),
            width=6,
            state="readonly",
            textvariable=self.min_bs_str,
        )
        self.min_bs_combo.pack(side=tk.LEFT, padx=(4, 8))
        self.min_bs_combo.bind("<<ComboboxSelected>>", lambda _e: self.start_analysis())

        ttk.Label(ctrl, text="Maks blokk:").pack(side=tk.LEFT)
        self.max_bs_combo = ttk.Combobox(
            ctrl,
            values=list(_BS_DISPLAY_TO_INT.keys()),
            width=6,
            state="readonly",
            textvariable=self.max_bs_str,
        )
        self.max_bs_combo.pack(side=tk.LEFT, padx=(4, 12))
        self.max_bs_combo.bind("<<ComboboxSelected>>", lambda _e: self.start_analysis())

        ttk.Label(ctrl, text="Kvalitet (Q):").pack(side=tk.LEFT)
        self.q_val_lbl = ttk.Label(ctrl, text=str(self.quality_var.get()), width=3, font=("Segoe UI", 9, "bold"))
        self.q_scale = ttk.Scale(
            ctrl,
            from_=10,
            to=95,
            orient=tk.HORIZONTAL,
            length=135,
            command=self._on_quality_slide,
        )
        self.q_scale.set(self.quality_var.get())
        self.q_scale.pack(side=tk.LEFT, padx=(5, 4))
        self.q_val_lbl.pack(side=tk.LEFT, padx=(0, 12))

        self.chk_rd = ttk.Checkbutton(
            ctrl,
            text="Auto RD-kurve",
            variable=self.auto_rd_var,
            command=self._on_toggle_auto_rd,
        )
        self.chk_rd.pack(side=tk.LEFT, padx=(0, 10))

        self.btn_run = ttk.Button(ctrl, text="Kjør nå", command=lambda: self.start_analysis(force=True))
        self.btn_run.pack(side=tk.LEFT, padx=(0, 5))

        self.btn_cancel = ttk.Button(ctrl, text="Avbryt", command=self._cancel_analysis, state=tk.DISABLED)
        self.btn_cancel.pack(side=tk.LEFT, padx=(0, 5))

        self.btn_save = ttk.Button(ctrl, text="Lagre PNG", command=self._save_figures, state=tk.DISABLED)
        self.btn_save.pack(side=tk.LEFT)

        # --- KPI-kort ---
        kpi_bar = ttk.Frame(self, padding=(10, 3))
        kpi_bar.pack(side=tk.TOP, fill=tk.X)

        self.kpi_vars = {
            "vs_base": tk.StringVar(value="—"),
            "vs_no_intra": tk.StringVar(value="—"),
            "bpp": tk.StringVar(value="—"),
            "psnr": tk.StringVar(value="—"),
            "verified": tk.StringVar(value="—"),
        }
        kpi_defs = [
            ("Kvadtre+Intra vs Baseline 8×8", "vs_base"),
            ("Gevinst av Intra på Kvadtre", "vs_no_intra"),
            ("Bitrate (8×8 → Kvad → +Intra)", "bpp"),
            ("PSNR (8×8 → Kvad → +Intra)", "psnr"),
            ("Bit-eksakt dekoding", "verified"),
        ]
        for title, key in kpi_defs:
            box = ttk.LabelFrame(kpi_bar, text=title, padding=(8, 3))
            box.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=3)
            ttk.Label(box, textvariable=self.kpi_vars[key], font=("Segoe UI", 9, "bold")).pack(anchor=tk.W)

        # --- Faner ---
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=(4, 4))
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        self.tab_visual = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_visual, text="Visuell: Uten vs. Med Intra")

        self.tab_comp = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_comp, text="Komprimering (Uten vs. Med Intra)")

        self.tab_breakdown = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_breakdown, text="Prediksjonsflate & Skalafordeling")

        self.tab_rd = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_rd, text="Rate-Distortion-kurve")

        self.tab_table = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_table, text="Resultattabell (10 konfig.)")
        self._build_table_tab()

        # --- Statuslinje nederst ---
        bottom = ttk.Frame(self, padding=(10, 5))
        bottom.pack(side=tk.BOTTOM, fill=tk.X)

        self.progress = ttk.Progressbar(bottom, mode="determinate", maximum=100, length=220)
        self.progress.pack(side=tk.LEFT, padx=(0, 10))
        ttk.Label(bottom, textvariable=self.status_var).pack(side=tk.LEFT)

    def _build_table_tab(self):
        cols = ("konfig", "intra", "bytes", "bpp", "endring", "psnr", "res_mse", "blokker", "fordeling", "verifisert")
        headings = {
            "konfig": "Konfigurasjon",
            "intra": "Intra",
            "bytes": "Bytes",
            "bpp": "BPP",
            "endring": "vs Base 8×8",
            "psnr": "PSNR (dB)",
            "res_mse": "Y Res. MSE",
            "blokker": "Y-blokker",
            "fordeling": "Arealfordeling (4 / 8 / 16 / 32)",
            "verifisert": "Dekoding",
        }
        widths = {
            "konfig": 215, "intra": 55, "bytes": 80, "bpp": 72, "endring": 98,
            "psnr": 82, "res_mse": 85, "blokker": 78, "fordeling": 240, "verifisert": 70,
        }

        frame = ttk.Frame(self.tab_table, padding=10)
        frame.pack(fill=tk.BOTH, expand=True)

        self.tree = ttk.Treeview(frame, columns=cols, show="headings", height=13)
        for c in cols:
            self.tree.heading(c, text=headings[c])
            anchor = tk.W if c in ("konfig", "fordeling") else (tk.CENTER if c == "intra" else tk.E)
            self.tree.column(c, width=widths[c], anchor=anchor)

        self.tree.tag_configure("baseline", background="#e8eff8")
        self.tree.tag_configure("quad_no", background="#f2f6ec")
        self.tree.tag_configure("best", background="#d8f0de", font=("Segoe UI", 9, "bold"))

        vsb = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)

    def _on_quality_slide(self, value: str):
        q = int(round(float(value)))
        prev = self.quality_var.get()
        self.quality_var.set(q)
        self.q_val_lbl.config(text=str(q))
        if q != prev:
            # Kort debounce (180 ms) så glidebryteren føles smidig og starter automatisk
            if self._debounce_job is not None:
                self.after_cancel(self._debounce_job)
            self._debounce_job = self.after(180, self.start_analysis)

    def _on_toggle_auto_rd(self):
        if self.auto_rd_var.get() and self._active_state is not None and self._active_state.get("rd_data") is None:
            self._trigger_lazy_rd()

    def _on_tab_changed(self, _event=None):
        current_tab = self.notebook.select()
        if current_tab == str(self.tab_rd):
            if self._active_state is not None and self._active_state.get("rd_data") is None and not self._rd_computing:
                self._trigger_lazy_rd()

    def _update_nav_buttons(self):
        has_nav = len(self.folder_images) > 1
        state = tk.NORMAL if has_nav else tk.DISABLED
        self.btn_prev.config(state=state)
        self.btn_next.config(state=state)

    def _on_key_prev(self, _event):
        if self.focus_get() is not self.entry_path and len(self.folder_images) > 1:
            self._prev_image()

    def _on_key_next(self, _event):
        if self.focus_get() is not self.entry_path and len(self.folder_images) > 1:
            self._next_image()

    def _step_folder_image(self, delta: int):
        if not self.folder_images or not self.image_path:
            return
        cur = os.path.abspath(self.image_path)
        try:
            idx = self.folder_images.index(cur)
        except ValueError:
            idx = 0
        nxt = self.folder_images[(idx + delta) % len(self.folder_images)]
        self.image_path = nxt
        self.path_entry_var.set(nxt)
        self.start_analysis()

    def _prev_image(self):
        self._step_folder_image(-1)

    def _next_image(self):
        self._step_folder_image(+1)

    def _choose_image(self):
        initial_dir = (
            os.path.dirname(self.image_path)
            if self.image_path and os.path.exists(os.path.dirname(self.image_path))
            else os.path.expanduser("~")
        )
        path = filedialog.askopenfilename(
            parent=self,
            title="Velg bildefil",
            initialdir=initial_dir,
            filetypes=[
                (
                    "Bildefiler",
                    "*.png *.PNG *.jpg *.JPG *.jpeg *.JPEG *.bmp *.BMP *.tif *.TIF *.tiff *.TIFF *.webp *.WEBP *.gif *.GIF",
                ),
                ("Alle filer", "*.*"),
            ],
        )
        if not path:
            return
        self._select_and_run_path(path)

    def _load_from_entry(self):
        raw = self.path_entry_var.get().strip()
        if not raw:
            self._use_synthetic()
            return
        self._select_and_run_path(raw)

    def _select_and_run_path(self, raw_path: str):
        cleaned = os.path.abspath(clean_file_path(raw_path))
        if not os.path.isfile(cleaned):
            messagebox.showerror("Fil ikke funnet", f"Kunne ikke finne filen:\n{cleaned}")
            return
        self.image_path = cleaned
        self.path_entry_var.set(cleaned)
        self.folder_images = list_sibling_images(cleaned)
        self._update_nav_buttons()
        self.start_analysis()

    def _use_synthetic(self):
        self.image_path = None
        self.path_entry_var.set("")
        self.folder_images = []
        self._update_nav_buttons()
        self.start_analysis()

    def _cancel_analysis(self):
        self._cancel_event.set()
        self._rd_computing = False
        self.status_var.set("Avbrutt.")
        self.btn_cancel.config(state=tk.DISABLED)

    def _update_progress(self, run_id: int, pct: float, msg: str):
        def _apply():
            if run_id == self._run_id:
                self.progress.configure(value=pct)
                self.status_var.set(msg)
        self.after(0, _apply)

    def _make_cache_key(self, img_path: str | None, max_size: int, quality: int, min_bs: int, max_bs: int) -> tuple:
        if img_path and os.path.isfile(img_path):
            mtime = os.path.getmtime(img_path)
            return (os.path.abspath(img_path), mtime, max_size, quality, min_bs, max_bs)
        return ("__synthetic__", 0.0, max_size, quality, min_bs, max_bs)

    def start_analysis(self, force: bool = False):
        if self._debounce_job is not None:
            self.after_cancel(self._debounce_job)
            self._debounce_job = None

        min_bs = _BS_DISPLAY_TO_INT.get(self.min_bs_str.get(), 4)
        max_bs = _BS_DISPLAY_TO_INT.get(self.max_bs_str.get(), 32)
        if min_bs > max_bs:
            min_bs, max_bs = max_bs, min_bs
            self.min_bs_str.set(f"{min_bs}×{min_bs}")
            self.max_bs_str.set(f"{max_bs}×{max_bs}")

        # Avbryt forrige tråd umiddelbart (<5 ms respons via cancel_event i kodeken)
        self._cancel_event.set()
        self._rd_computing = False
        self._run_id += 1
        run_id = self._run_id

        quality = int(self.quality_var.get())
        max_size = int(self.max_size_var.get())
        img_path = self.image_path
        cache_key = self._make_cache_key(img_path, max_size, quality, min_bs, max_bs)
        self._active_cache_key = cache_key

        # Umiddelbart 0 ms cache-treff hvis brukeren blar tilbake til et allerede sett bilde!
        if not force and cache_key in self._result_cache:
            self._result_cache.move_to_end(cache_key)
            cached = self._result_cache[cache_key]
            self._active_state = cached
            self._render_stage1(run_id, cached, elapsed=0.0, from_cache=True)
            if cached.get("all_results") is not None:
                self._render_stage2(run_id, cached, elapsed=0.0, from_cache=True)
            if cached.get("rd_data") is not None:
                self._render_stage3_rd(run_id, cached, elapsed=0.0, from_cache=True)
            elif self.auto_rd_var.get() or self.notebook.select() == str(self.tab_rd):
                self._trigger_lazy_rd()
            return

        cancel_ev = threading.Event()
        self._cancel_event = cancel_ev
        self.btn_cancel.config(state=tk.NORMAL)
        self.progress.configure(value=5)
        src_name = os.path.basename(img_path) if img_path else "Syntetisk testbilde"
        self.status_var.set(f"Laster {src_name} ...")

        want_rd_now = bool(self.auto_rd_var.get() or self.notebook.select() == str(self.tab_rd))
        thread = threading.Thread(
            target=self._run_progressive_worker,
            args=(run_id, cancel_ev, cache_key, img_path, quality, max_size, min_bs, max_bs, want_rd_now),
            daemon=True,
        )
        self._worker_thread = thread
        thread.start()

    def _run_progressive_worker(
        self,
        run_id: int,
        cancel_ev: threading.Event,
        cache_key: tuple,
        img_path: str | None,
        quality: int,
        max_size: int,
        min_bs: int,
        max_bs: int,
        want_rd_now: bool,
    ):
        try:
            t0 = time.perf_counter()
            img = load_image(img_path, max_size=max_size)
            if cancel_ev.is_set():
                return

            src_name = os.path.basename(img_path) if img_path else "Syntetisk testbilde"

            # --- STEG 1: Kjerne-sammenligning (raskest mulig visuell oppdatering!) ---
            self._update_progress(run_id, 12, f"Steg 1/2: Koder {src_name} (Baseline & Kvadtre)...")
            baseline_8 = compress_image(img, quality, 8, 8, use_prediction=False, cancel_event=cancel_ev)
            if min_bs < max_bs:
                quad_no_pred = compress_image(img, quality, min_bs, max_bs, use_prediction=False, cancel_event=cancel_ev)
                quad_intra = compress_image(img, quality, min_bs, max_bs, use_prediction=True, cancel_event=cancel_ev)
            elif min_bs == 8:
                quad_no_pred = baseline_8
                quad_intra = compress_image(img, quality, 8, 8, use_prediction=True, cancel_event=cancel_ev)
            else:
                quad_no_pred = compress_image(img, quality, min_bs, min_bs, use_prediction=False, cancel_event=cancel_ev)
                quad_intra = compress_image(img, quality, min_bs, min_bs, use_prediction=True, cancel_event=cancel_ev)

            if cancel_ev.is_set():
                return

            t_s1 = time.perf_counter() - t0
            state = {
                "src_name": src_name,
                "img": img,
                "quality": quality,
                "min_bs": min_bs,
                "max_bs": max_bs,
                "baseline": baseline_8,
                "quad_no_pred": quad_no_pred,
                "quad_intra": quad_intra,
                "all_results": None,
                "rd_data": None,
            }
            self.after(0, lambda st=state, dt=t_s1: self._render_stage1(run_id, st, dt))

            # --- STEG 2: Resterende faste blokkstørrelser (uten & med Intra) ---
            by_key = {
                (8, 8, False): baseline_8,
                (min_bs, max_bs, False): quad_no_pred,
                (min_bs, max_bs, True): quad_intra,
            }
            ordered_specs = [
                (4, 4, False), (4, 4, True),
                (8, 8, False), (8, 8, True),
                (16, 16, False), (16, 16, True),
                (32, 32, False), (32, 32, True),
            ]
            if min_bs < max_bs:
                ordered_specs.extend([(min_bs, max_bs, False), (min_bs, max_bs, True)])

            missing = [sp for sp in ordered_specs if sp not in by_key]
            for i_m, (mn, mx, up) in enumerate(missing):
                if cancel_ev.is_set():
                    return
                pct = 45.0 + 48.0 * (i_m / max(1, len(missing)))
                tag = "+ Intra" if up else "uten Intra"
                self._update_progress(run_id, pct, f"Steg 2/2: Fast {mn}×{mn} ({tag})...")
                by_key[(mn, mx, up)] = compress_image(
                    img, quality, mn, mx, use_prediction=up, need_maps=False, cancel_event=cancel_ev
                )

            if cancel_ev.is_set():
                return

            state["all_results"] = [by_key[sp] for sp in ordered_specs]
            t_s2 = time.perf_counter() - t0
            self.after(0, lambda st=state, ck=cache_key, dt=t_s2: self._finish_stage2(run_id, ck, st, dt, want_rd_now))

        except EncodeCancelled:
            return
        except Exception as exc:
            self.after(0, lambda err=exc: self._handle_error(run_id, err))

    def _trigger_lazy_rd(self):
        if self._active_state is None or self._rd_computing:
            return
        st = self._active_state
        run_id = self._run_id
        cancel_ev = self._cancel_event
        if cancel_ev.is_set():
            cancel_ev = threading.Event()
            self._cancel_event = cancel_ev

        self._rd_computing = True
        self.btn_cancel.config(state=tk.NORMAL)
        self.progress.configure(value=15)
        self.status_var.set("Beregner Rate-Distortion-kurve (5 kvalitetsnivåer)...")

        thread = threading.Thread(
            target=self._run_rd_worker,
            args=(run_id, cancel_ev, st),
            daemon=True,
        )
        thread.start()

    def _run_rd_worker(self, run_id: int, cancel_ev: threading.Event, st: dict):
        try:
            t0 = time.perf_counter()
            img = st["img"]
            min_bs = st["min_bs"]
            max_bs = st["max_bs"]
            q_cur = st["quality"]
            qualities = [15, 30, 50, 75, 90]

            # Gjenbruk allerede beregnede resultater ved gjeldende Q hvis Q er i listen!
            reuse = {}
            if st.get("all_results"):
                for r in st["all_results"]:
                    reuse[(r.quality, r.min_block_size, r.max_block_size, r.use_prediction)] = r

            series_defs = [
                ("Baseline 8×8 (uten Intra)", 8, 8, False),
                ("Fast 16×16 (uten Intra)", 16, 16, False),
                ("Fast 8×8 (+ Intra)", 8, 8, True),
                (st["quad_no_pred"].name, min_bs, max_bs, False),
                (st["quad_intra"].name, min_bs, max_bs, True),
            ]
            rd_data = {lbl: [] for lbl, *_ in series_defs}
            total = len(qualities) * len(series_defs)
            done = 0

            for q in qualities:
                for lbl, mn, mx, up in series_defs:
                    if cancel_ev.is_set():
                        return
                    key_r = (q, mn, mx, up)
                    if key_r in reuse:
                        res = reuse[key_r]
                    else:
                        self._update_progress(run_id, 10.0 + 85.0 * (done / total), f"RD-kurve: {lbl} ved Q={q}...")
                        res = compress_image(
                            img,
                            q,
                            mn,
                            mx,
                            use_prediction=up,
                            verify_roundtrip=False,
                            need_maps=False,
                            cancel_event=cancel_ev,
                        )
                    rd_data[lbl].append(res)
                    done += 1

            if cancel_ev.is_set():
                return

            st["rd_data"] = rd_data
            dt = time.perf_counter() - t0
            self.after(0, lambda: self._render_stage3_rd(run_id, st, dt))
        except EncodeCancelled:
            return
        except Exception as exc:
            self.after(0, lambda err=exc: self._handle_error(run_id, err))

    def _embed_figure(self, tab: ttk.Frame, key: str, fig):
        for child in tab.winfo_children():
            child.destroy()

        if fig is None:
            ttk.Label(
                tab,
                text="Klikk på denne fanen (eller huk av 'Auto RD-kurve') for å beregne RD-kurven.",
                padding=20,
            ).pack()
            return

        canvas = FigureCanvasTkAgg(fig, master=tab)
        canvas.draw()
        toolbar = NavigationToolbar2Tk(canvas, tab, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side=tk.BOTTOM, fill=tk.X)
        canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.canvas_widgets[key] = (canvas, toolbar)

    def _render_stage1(self, run_id: int, st: dict, elapsed: float, from_cache: bool = False):
        if run_id != self._run_id:
            return
        self._active_state = st
        baseline = st["baseline"]
        quad_no_pred = st["quad_no_pred"]
        quad_intra = st["quad_intra"]
        img = st["img"]

        sav_base = (1.0 - quad_intra.total_bytes / max(1, baseline.total_bytes)) * 100.0
        sav_intra = (1.0 - quad_intra.total_bytes / max(1, quad_no_pred.total_bytes)) * 100.0
        bp = f"{baseline.psnr_db:.2f}" if np.isfinite(baseline.psnr_db) else "∞"
        qp = f"{quad_no_pred.psnr_db:.2f}" if np.isfinite(quad_no_pred.psnr_db) else "∞"
        ip = f"{quad_intra.psnr_db:.2f}" if np.isfinite(quad_intra.psnr_db) else "∞"

        self.kpi_vars["vs_base"].set(f"{sav_base:+.1f}% ({baseline.total_bytes:,} → {quad_intra.total_bytes:,} B)")
        self.kpi_vars["vs_no_intra"].set(f"{sav_intra:+.1f}% ({quad_no_pred.total_bytes:,} → {quad_intra.total_bytes:,} B)")
        self.kpi_vars["bpp"].set(f"{baseline.bpp:.3f} → {quad_no_pred.bpp:.3f} → {quad_intra.bpp:.3f}")
        self.kpi_vars["psnr"].set(f"{bp} → {qp} → {ip} dB")
        s1_ok = baseline.roundtrip_verified and quad_no_pred.roundtrip_verified and quad_intra.roundtrip_verified
        self.kpi_vars["verified"].set("3/3 OK (laster resten...)" if (s1_ok and not from_cache) else ("OK" if s1_ok else "FEIL"))

        fig_vis = build_visual_quadtree_intra_fig(img, baseline, quad_no_pred, quad_intra)
        fig_brk = build_prediction_and_size_breakdown_fig(baseline, quad_intra, quad_no_pred)
        self.current_figs = {
            "fig3_visual_quadtree_intra.png": fig_vis,
            "fig4_prediction_and_scales.png": fig_brk,
        }
        self._embed_figure(self.tab_visual, "visual", fig_vis)
        self._embed_figure(self.tab_breakdown, "breakdown", fig_brk)
        if st.get("rd_data") is None:
            self._embed_figure(self.tab_rd, "rd", None)

        self.btn_save.config(state=tk.NORMAL)
        if not from_cache:
            self.progress.configure(value=45)
            self.status_var.set(
                f"Visuell klar på {elapsed:.2f} s ({st['src_name']} {img.shape[1]}×{img.shape[0]}) — fullfører sammenligning..."
            )

    def _finish_stage2(self, run_id: int, cache_key: tuple, st: dict, elapsed: float, want_rd_now: bool):
        if run_id != self._run_id:
            return
        self._result_cache[cache_key] = st
        self._result_cache.move_to_end(cache_key)
        if len(self._result_cache) > self._max_result_cache:
            self._result_cache.popitem(last=False)

        self._render_stage2(run_id, st, elapsed, from_cache=False)
        if want_rd_now:
            self._trigger_lazy_rd()

    def _render_stage2(self, run_id: int, st: dict, elapsed: float, from_cache: bool = False):
        if run_id != self._run_id:
            return
        all_results = st["all_results"]
        baseline = st["baseline"]
        quad_no_pred = st["quad_no_pred"]
        quad_intra = st["quad_intra"]
        img = st["img"]

        all_ok = all(r.roundtrip_verified for r in all_results)
        self.kpi_vars["verified"].set(f"{len(all_results)}/{len(all_results)} OK" if all_ok else "FEIL")

        fig_comp = build_comparison_fig(all_results, baseline)
        self.current_figs["fig1_comparison.png"] = fig_comp
        self._embed_figure(self.tab_comp, "comp", fig_comp)

        for item in self.tree.get_children():
            self.tree.delete(item)
        for r in all_results:
            sav = (1.0 - r.total_bytes / max(1, baseline.total_bytes)) * 100.0
            sav_str = "referanse" if r is baseline else f"{sav:+.2f}%"
            psnr_str = f"{r.psnr_db:.2f}" if np.isfinite(r.psnr_db) else "∞"
            res_str = f"{r.y_residual_energy:.1f}" if r.y_residual_energy > 0 else "—"
            p = r.y_size_area_pct
            dist_str = f"4:{p[4]:4.1f}% | 8:{p[8]:4.1f}% | 16:{p[16]:4.1f}% | 32:{p[32]:4.1f}%"
            if r is baseline:
                tag = ("baseline",)
            elif r is quad_intra:
                tag = ("best",)
            elif r is quad_no_pred:
                tag = ("quad_no",)
            else:
                tag = ()
            self.tree.insert(
                "",
                tk.END,
                values=(
                    r.name,
                    "Ja" if r.use_prediction else "Nei",
                    f"{r.total_bytes:,}",
                    f"{r.bpp:.3f}",
                    sav_str,
                    psnr_str,
                    res_str,
                    f"{len(r.y_block_list):,}",
                    dist_str,
                    "OK" if r.roundtrip_verified else "FEIL",
                ),
                tags=tag,
            )

        self.progress.configure(value=100)
        self.btn_cancel.config(state=tk.DISABLED)
        nav_hint = ""
        if len(self.folder_images) > 1 and self.image_path:
            try:
                idx = self.folder_images.index(os.path.abspath(self.image_path)) + 1
                nav_hint = f" [{idx}/{len(self.folder_images)}]"
            except ValueError:
                pass
        if from_cache:
            self.status_var.set(
                f"Instant fra cache — {st['src_name']}{nav_hint} ({img.shape[1]}×{img.shape[0]}), Q={st['quality']}."
            )
        else:
            self.status_var.set(
                f"Klar på {elapsed:.2f} s — {st['src_name']}{nav_hint} ({img.shape[1]}×{img.shape[0]}), Q={st['quality']}."
            )

    def _render_stage3_rd(self, run_id: int, st: dict, elapsed: float, from_cache: bool = False):
        if run_id != self._run_id:
            return
        self._rd_computing = False
        fig_rd = build_rd_curves_fig(st["rd_data"])
        self.current_figs["fig2_rd_curve.png"] = fig_rd
        self._embed_figure(self.tab_rd, "rd", fig_rd)
        self.progress.configure(value=100)
        self.btn_cancel.config(state=tk.DISABLED)
        if not from_cache:
            self.status_var.set(f"RD-kurve klar (+{elapsed:.2f} s) — {st['src_name']}.")

    def _handle_error(self, run_id: int, exc: Exception):
        if run_id != self._run_id:
            return
        self._rd_computing = False
        self.progress.configure(value=0)
        self.status_var.set(f"Feil: {exc}")
        self.btn_cancel.config(state=tk.DISABLED)
        messagebox.showerror("Feil under kjøring", str(exc))

    def _save_figures(self):
        if not self.current_figs:
            return
        out_dir = filedialog.askdirectory(
            parent=self,
            title="Velg mappe for å lagre PNG-figurer",
            initialdir=os.path.dirname(os.path.abspath(__file__)),
        )
        if not out_dir:
            return
        saved = save_all_figures(self.current_figs, out_dir)
        names = "\n".join(os.path.basename(p) for p in saved)
        messagebox.showinfo("Figurer lagret", f"Lagret {len(saved)} PNG-filer i:\n{out_dir}\n\n{names}")


def launch_gui(
    image_path: str | None = None,
    quality: int = 50,
    min_block_size: int = 4,
    max_block_size: int = 32,
):
    app = QuadtreeIntraGUI(
        initial_image=image_path,
        initial_quality=quality,
        initial_min_bs=min_block_size,
        initial_max_bs=max_block_size,
    )
    app.mainloop()


if __name__ == "__main__":
    launch_gui()
