"""Tkinter GUI mode for SONAPSE-SUPERMIX-TRANSFER (zero extra dependencies)."""
import json
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
from collections import defaultdict
import numpy as np

from task_env import GRID_SIZE, observe, apply_corruption, step_env
from eval_utils import load_split, REGIMES
from controls import RandomWalkPolicy, MapperExpertPolicy

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


class SonapseGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("SONAPSE-SUPERMIX-TRANSFER — GUI Mode")
        self.geometry("960x680")

        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=8, pady=8)

        self._build_results_tab()
        self._build_visualizer_tab()
        self._build_runner_tab()
        self.refresh_results()

    # ---------------- Results Tab ----------------
    def _build_results_tab(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="Results & Verdict")

        ctrl = ttk.Frame(tab)
        ctrl.pack(fill="x", pady=6)

        ttk.Label(ctrl, text="Registry:").pack(side="left", padx=4)
        self.reg_var = tk.StringVar(value="sealed_results_registry.json")
        reg_cb = ttk.Combobox(
            ctrl, textvariable=self.reg_var, state="readonly", width=28,
            values=["sealed_results_registry.json", "val_results_registry.json"]
        )
        reg_cb.pack(side="left", padx=4)
        reg_cb.bind("<<ComboboxSelected>>", lambda e: self.refresh_results())

        ttk.Label(ctrl, text="Split:").pack(side="left", padx=4)
        self.split_var = tk.StringVar(value="sealed_test_ood_layout")
        self.split_cb = ttk.Combobox(
            ctrl, textvariable=self.split_var, state="readonly", width=24,
            values=["sealed_test_id", "sealed_test_ood_layout", "sealed_test_ood_class", "validation"]
        )
        self.split_cb.pack(side="left", padx=4)
        self.split_cb.bind("<<ComboboxSelected>>", lambda e: self.refresh_results())

        ttk.Label(ctrl, text="Regime:").pack(side="left", padx=4)
        self.regime_var = tk.StringVar(value="clean")
        regm_cb = ttk.Combobox(ctrl, textvariable=self.regime_var, state="readonly", width=14, values=REGIMES)
        regm_cb.pack(side="left", padx=4)
        regm_cb.bind("<<ComboboxSelected>>", lambda e: self.refresh_results())

        ttk.Button(ctrl, text="Refresh", command=self.refresh_results).pack(side="left", padx=8)

        cols = ("arm", "bytes", "success", "retention")
        self.tree = ttk.Treeview(tab, columns=cols, show="headings", height=12)
        self.tree.heading("arm", text="Arm")
        self.tree.heading("bytes", text="Total Bytes")
        self.tree.heading("success", text="Mean Success (%)")
        self.tree.heading("retention", text="Retention vs Native (%)")
        self.tree.column("arm", width=220)
        self.tree.column("bytes", width=120, anchor="e")
        self.tree.column("success", width=150, anchor="e")
        self.tree.column("retention", width=180, anchor="e")
        self.tree.pack(fill="x", padx=4, pady=4)

        self.verdict_lbl = ttk.Label(tab, text="", justify="left", font=("Consolas", 10))
        self.verdict_lbl.pack(fill="both", expand=True, padx=6, pady=6)

    def refresh_results(self):
        for row in self.tree.get_children():
            self.tree.delete(row)
        path = RESULTS_DIR / self.reg_var.get()
        if not path.exists():
            self.verdict_lbl.config(text=f"File not found: {path}")
            return
        rows = json.loads(path.read_text())
        sp = self.split_var.get()
        rg = self.regime_var.get()

        grouped = defaultdict(list)
        bytes_map = {}
        for r in rows:
            if r["split"] == sp and r["regime"] == rg:
                grouped[r["arm"]].append(r["success"])
                bytes_map[r["arm"]] = r["bytes"]

        native_mean = float(np.mean(grouped["native_ceiling"])) if grouped["native_ceiling"] else 0.0
        order = [
            "random_walk", "shuffled_adapter", "reset_state", "mapper_expert",
            "byte_matched_gru", "native_ceiling", "recon_transfer", "jepa_transfer", "recon_transfer_m01"
        ]
        for arm in order:
            if arm not in grouped:
                continue
            m = float(np.mean(grouped[arm]))
            ret = f"{(m / native_mean * 100):.1f}%" if native_mean > 0 else "N/A"
            self.tree.insert("", "end", values=(arm, f"{bytes_map[arm]:,}", f"{m*100:.1f}%", ret))

        self.verdict_lbl.config(
            text=(
                f"Split: {sp} | Regime: {rg} | Native Ceiling: {native_mean*100:.1f}%\n"
                "Preregistered Bars: H1 >= 70% retention (>= 80% breakthrough), H4 <= 64 KB & beat byte_matched_gru.\n"
                "See VERDICT.md for full per-hypothesis outcomes."
            )
        )

    # ---------------- Visualizer Tab ----------------
    def _build_visualizer_tab(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="Episode Visualizer")

        top = ttk.Frame(tab)
        top.pack(fill="x", pady=6)

        ttk.Label(top, text="Split:").pack(side="left", padx=4)
        self.vis_split = tk.StringVar(value="sealed_test_ood_layout")
        ttk.Combobox(
            top, textvariable=self.vis_split, state="readonly", width=22,
            values=["validation", "sealed_test_id", "sealed_test_ood_layout", "sealed_test_ood_class"]
        ).pack(side="left", padx=4)

        ttk.Label(top, text="Ep #:").pack(side="left", padx=4)
        self.vis_ep = tk.IntVar(value=0)
        ttk.Spinbox(top, from_=0, to=511, textvariable=self.vis_ep, width=6).pack(side="left", padx=4)

        ttk.Label(top, text="Policy:").pack(side="left", padx=4)
        self.vis_pol = tk.StringVar(value="mapper_expert")
        ttk.Combobox(top, textvariable=self.vis_pol, state="readonly", width=15,
                     values=["mapper_expert", "random_walk"]).pack(side="left", padx=4)

        ttk.Label(top, text="Regime:").pack(side="left", padx=4)
        self.vis_reg = tk.StringVar(value="clean")
        ttk.Combobox(top, textvariable=self.vis_reg, state="readonly", width=12, values=REGIMES).pack(side="left", padx=4)

        ttk.Button(top, text="Load", command=self.load_episode).pack(side="left", padx=4)
        ttk.Button(top, text="Step", command=self.step_episode).pack(side="left", padx=4)

        self.canvas = tk.Canvas(tab, width=360, height=360, bg="white")
        self.canvas.pack(pady=10)
        self.vis_status = ttk.Label(tab, text="Click 'Load' to start an episode.", font=("Consolas", 10))
        self.vis_status.pack(pady=4)

        self.ep_state = None
        self.load_episode()

    def load_episode(self):
        try:
            eps = load_split(self.vis_split.get())
        except Exception as e:
            self.vis_status.config(text=f"Error loading split: {e}")
            return
        idx = max(0, min(self.vis_ep.get(), len(eps) - 1))
        ep = eps[idx]
        pol = MapperExpertPolicy() if self.vis_pol.get() == "mapper_expert" else RandomWalkPolicy()
        pol.reset()
        self.ep_state = {
            "grid": np.array(ep["grid"], dtype=np.int32),
            "pos": tuple(ep["start"]),
            "goal": tuple(ep["goal"]),
            "delay": ep["delay"],
            "t": 0,
            "prev_obs": None,
            "pol": pol,
            "rng": np.random.default_rng(101),
            "done": False,
        }
        self._draw_grid()

    def step_episode(self):
        st = self.ep_state
        if st is None or st["done"]:
            return
        raw = observe(st["grid"], st["pos"], st["goal"], st["t"], st["delay"], modality=1)
        obs = apply_corruption(raw, self.vis_reg.get(), st["rng"], prev_obs=st["prev_obs"])
        st["prev_obs"] = raw
        act = st["pol"](obs, st["t"], st["rng"])
        st["pos"] = step_env(st["grid"], st["pos"], act)
        st["t"] += 1
        if st["pos"] == st["goal"] or st["t"] >= 24:
            st["done"] = True
        self._draw_grid()

    def _draw_grid(self):
        st = self.ep_state
        self.canvas.delete("all")
        cell = 40
        grid = st["grid"]
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                x0, y0 = c * cell, r * cell
                fill = "#2c3e50" if grid[r, c] == 1 else "#ecf0f1"
                self.canvas.create_rectangle(x0, y0, x0 + cell, y0 + cell, fill=fill, outline="#bdc3c7")
        gr, gc = st["goal"]
        self.canvas.create_oval(gc * cell + 6, gr * cell + 6, (gc + 1) * cell - 6, (gr + 1) * cell - 6, fill="#27ae60")
        ar, ac = st["pos"]
        self.canvas.create_oval(ac * cell + 8, ar * cell + 8, (ac + 1) * cell - 8, (ar + 1) * cell - 8, fill="#e74c3c")
        cue_str = "CUE VISIBLE" if st["t"] == 0 else "CUE OCCLUDED"
        status = "GOAL REACHED!" if st["pos"] == st["goal"] else ("MAX STEPS" if st["done"] else cue_str)
        self.vis_status.config(text=f"t={st['t']} | pos={st['pos']} | goal={st['goal']} | {status}")

    # ---------------- Runner Tab ----------------
    def _build_runner_tab(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="Run Pipeline")

        btns = ttk.Frame(tab)
        btns.pack(fill="x", pady=8)
        ttk.Button(btns, text="Verify/Generate Manifests", command=lambda: self._run_cmd([sys.executable, "src/generate_manifests.py"])).pack(side="left", padx=6)
        ttk.Button(btns, text="Run Validation (Phases 1-3)", command=lambda: self._run_cmd([sys.executable, "src/train_and_eval.py"])).pack(side="left", padx=6)
        ttk.Button(btns, text="Run Sealed OOD (Phase 4)", command=lambda: self._run_cmd([sys.executable, "src/train_and_eval.py", "--sealed"])).pack(side="left", padx=6)

        self.log_box = tk.Text(tab, height=28, font=("Consolas", 9))
        self.log_box.pack(fill="both", expand=True, padx=6, pady=6)

    def _run_cmd(self, cmd):
        self.log_box.insert("end", f"\n$ {' '.join(cmd)}\n")
        self.log_box.see("end")

        def worker():
            proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                self.after(0, lambda l=line: (self.log_box.insert("end", l), self.log_box.see("end")))
            proc.wait()
            self.after(0, lambda: (self.log_box.insert("end", f"[Exited {proc.returncode}]\n"), self.refresh_results()))

        threading.Thread(target=worker, daemon=True).start()


if __name__ == "__main__":
    app = SonapseGUI()
    app.mainloop()
