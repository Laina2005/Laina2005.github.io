"""重力匹配导航仿真系统图形界面（参数界面 + 显示界面）。

布局（参照课件设备仿真/匹配仿真软件界面）：
  左侧：航迹与地图、惯导系统、重力仪系统、匹配算法四组参数，
        运行控制与结果导出按钮；
  右侧：重力基准图与航迹、位置误差曲线、重力剖面、匹配诊断
        四联显示，底部为精度指标表与运行日志。
运行：python gui_app.py
"""
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from .config import SimConfig, NMILE_M
from .simulation import run_simulation
from .environment import LINES
from . import plotting  # noqa: F401  (统一字体设置)


class ParamField:
    def __init__(self, parent, row, label, default, width=10):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="e", padx=3, pady=2)
        self.var = tk.StringVar(value=str(default))
        ttk.Entry(parent, textvariable=self.var, width=width).grid(
            row=row, column=1, sticky="w", padx=3, pady=2)

    def get_float(self):
        return float(self.var.get())


class GravityMatchingApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("海洋重力匹配导航仿真系统")
        # 窗口尺寸按屏幕自适应，避免小屏/缩放下右侧显示区被裁掉
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w = max(1080, min(1520, sw - 40))
        h = max(680, min(940, sh - 90))
        self.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}+{max(0, (sh - h) // 2 - 10)}")
        self.minsize(1080, 680)
        self.result = None
        self._build_ui()

    # ------------------------------------------------------------ 界面构建
    def _build_ui(self):
        left = ttk.Frame(self, padding=8)
        left.pack(side="left", fill="y")
        right = ttk.Frame(self, padding=8)
        right.pack(side="right", fill="both", expand=True)

        # 航迹与地图
        f = ttk.LabelFrame(left, text="航迹与重力基准图", padding=6)
        f.pack(fill="x", pady=4)
        ttk.Label(f, text="测线").grid(row=0, column=0, sticky="e", padx=3)
        self.line_var = tk.StringVar(value="1")
        ttk.Combobox(f, textvariable=self.line_var, width=28, state="readonly",
                     values=[f"{k}：{v['name']}" for k, v in LINES.items()]).grid(
            row=0, column=1, sticky="w", padx=3)
        self.p_speed = ParamField(f, 1, "航速 (m/s)", 7.5)
        self.p_dur = ParamField(f, 2, "时长 (s)", 7200)
        self.p_maperr = ParamField(f, 3, "基准图误差 (mGal)", 1.0)
        self.p_mapseed = ParamField(f, 4, "地图种子", 20261206)

        # 惯导系统
        f = ttk.LabelFrame(left, text="惯性导航系统参数", padding=6)
        f.pack(fill="x", pady=4)
        self.p_ie = ParamField(f, 0, "初始东向误差 (m)", 3000)
        self.p_in = ParamField(f, 1, "初始北向误差 (m)", -2800)
        self.p_gb = ParamField(f, 2, "陀螺漂移 (°/h)", 0.005)
        self.p_ab = ParamField(f, 3, "加计偏置 (μg)", 5)
        self.p_tilt = ParamField(f, 4, "初始倾斜 (角秒)", 20)

        # 重力仪系统
        f = ttk.LabelFrame(left, text="重力仪系统参数", padding=6)
        f.pack(fill="x", pady=4)
        self.p_noise = ParamField(f, 0, "量测噪声 (mGal)", 1.5)
        self.p_gbias = ParamField(f, 1, "重力仪偏置 (mGal)", 0.3)
        self.p_drift = ParamField(f, 2, "漂移 (mGal/h)", 0.05)
        self.p_tau = ParamField(f, 3, "低通时间常数 (s)", 20)
        self.p_samp = ParamField(f, 4, "匹配采样间隔 (s)", 10)

        # 匹配算法
        f = ttk.LabelFrame(left, text="匹配算法参数", padding=6)
        f.pack(fill="x", pady=4)
        ttk.Label(f, text="算法").grid(row=0, column=0, sticky="e", padx=3)
        self.algo_var = tk.StringVar(value="combined")
        ttk.Combobox(f, textvariable=self.algo_var, width=14, state="readonly",
                     values=["tercom", "sitan", "combined", "tercom_iccp", "sitan_bank"]).grid(
            row=0, column=1, sticky="w", padx=3)
        ttk.Label(f, text="tercom=批处理相关，sitan=卡尔曼滤波，combined=组合").grid(
            row=1, column=0, columnspan=2, sticky="w", padx=3)
        self.p_win = ParamField(f, 2, "匹配窗口 (s)", 900)
        self.p_upd = ParamField(f, 3, "更新间隔 (s)", 60)
        self.p_rad = ParamField(f, 4, "搜索半径 (m)", 5000)
        self.p_corr = ParamField(f, 5, "相关门限", 0.70)

        # 控制
        f = ttk.LabelFrame(left, text="仿真控制", padding=6)
        f.pack(fill="x", pady=4)
        self.btn_run = ttk.Button(f, text="运行仿真", command=self.on_run)
        self.btn_run.grid(row=0, column=0, padx=4, pady=3)
        ttk.Button(f, text="导出结果图", command=self.on_export_fig).grid(
            row=0, column=1, padx=4, pady=3)
        ttk.Button(f, text="导出数据 (CSV)", command=self.on_export_csv).grid(
            row=1, column=0, padx=4, pady=3)
        ttk.Button(f, text="恢复默认参数", command=self.on_reset).grid(
            row=1, column=1, padx=4, pady=3)
        self.progress = ttk.Progressbar(f, length=240, mode="determinate")
        self.progress.grid(row=2, column=0, columnspan=2, pady=4)
        self.status = ttk.Label(f, text="就绪")
        self.status.grid(row=3, column=0, columnspan=2, sticky="w")

        # 显示区
        self.fig = Figure(figsize=(10.5, 6.4), dpi=100)
        self.axes = self.fig.subplots(2, 2)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.metrics_text = tk.Text(right, height=7, font=("TkDefaultFont", 10))
        self.metrics_text.pack(fill="x", pady=4)
        self._draw_placeholder()

    def _draw_placeholder(self):
        for ax in self.axes.ravel():
            ax.clear()
            ax.text(0.5, 0.5, "设置参数后点击“运行仿真”", ha="center", va="center",
                    transform=ax.transAxes, color="gray")
        self.canvas.draw()

    # ------------------------------------------------------------ 参数收集
    def collect_config(self) -> SimConfig:
        cfg = SimConfig()
        cfg.traj.line_id = int(self.line_var.get().split("：")[0])
        cfg.traj.speed_ms = self.p_speed.get_float()
        cfg.traj.duration_s = self.p_dur.get_float()
        cfg.map.map_error_mgal = self.p_maperr.get_float()
        cfg.map.seed = int(self.p_mapseed.get_float())
        cfg.ins.init_err_e_m = self.p_ie.get_float()
        cfg.ins.init_err_n_m = self.p_in.get_float()
        cfg.ins.gyro_bias_deg_h = self.p_gb.get_float()
        cfg.ins.accel_bias_ug = self.p_ab.get_float()
        cfg.ins.init_tilt_arcsec = self.p_tilt.get_float()
        cfg.grav.noise_mgal = self.p_noise.get_float()
        cfg.grav.bias_mgal = self.p_gbias.get_float()
        cfg.grav.drift_mgal_h = self.p_drift.get_float()
        cfg.grav.tau_s = self.p_tau.get_float()
        cfg.grav.sample_dt_s = self.p_samp.get_float()
        cfg.match.algorithm = self.algo_var.get()
        cfg.match.window_s = self.p_win.get_float()
        cfg.match.update_s = self.p_upd.get_float()
        cfg.match.search_radius_m = self.p_rad.get_float()
        cfg.match.corr_threshold = self.p_corr.get_float()
        return cfg

    # ------------------------------------------------------------ 运行与显示
    def on_run(self):
        try:
            cfg = self.collect_config()
        except ValueError:
            messagebox.showerror("参数错误", "参数须为数字，请检查输入。")
            return
        self.btn_run.config(state="disabled")
        self.status.config(text="仿真运行中…")
        # 工作线程只写队列，界面更新统一由主线程轮询完成（Tk 线程安全）
        q = queue.Queue()

        def worker():
            try:
                r = run_simulation(cfg, progress_cb=lambda p: q.put(("progress", p)))
                q.put(("result", r))
            except Exception as e:  # 界面层兜底，错误信息如实呈现
                q.put(("error", str(e)))

        def poll():
            try:
                while True:
                    kind, payload = q.get_nowait()
                    if kind == "progress":
                        self.progress.config(value=payload * 100)
                    elif kind == "result":
                        self._show_result(payload)
                        return
                    elif kind == "error":
                        messagebox.showerror("仿真失败", payload)
                        self.btn_run.config(state="normal")
                        return
            except queue.Empty:
                pass
            self.after(100, poll)

        threading.Thread(target=worker, daemon=True).start()
        self.after(100, poll)

    def _show_result(self, r):
        self.result = r
        gmap = r["gmap"]
        ax = self.axes[0, 0]
        ax.clear()
        ax.contourf(gmap.x / 1000, gmap.y / 1000, gmap.ref_field, levels=12,
                    cmap="RdYlBu_r", alpha=0.6)
        xt, yt = r["x_true"] / 1000, r["y_true"] / 1000
        ax.plot(xt, yt, color="#1a5276", lw=1.8, label="真值")
        ax.plot(xt + r["dp_pure"][:, 0] / 1000, yt + r["dp_pure"][:, 1] / 1000,
                color="#c0392b", lw=1.0, ls="--", label="纯惯导")
        ax.plot(xt + r["dp_corr"][:, 0] / 1000, yt + r["dp_corr"][:, 1] / 1000,
                color="#148f77", lw=1.5, label="匹配后")
        ax.set_title("重力基准图与航迹"); ax.set_xlabel("东向 / km")
        ax.set_ylabel("北向 / km"); ax.legend(fontsize=8); ax.set_aspect("equal")

        ax = self.axes[0, 1]
        ax.clear()
        ax.plot(r["t"] / 3600, r["err_pure"] / NMILE_M, color="#c0392b", lw=1.2,
                label="纯惯导")
        ax.plot(r["t"] / 3600, r["err_corr"] / NMILE_M, color="#148f77", lw=1.5,
                label="匹配后")
        ax.set_title("水平位置误差"); ax.set_xlabel("时间 / h")
        ax.set_ylabel("误差 / nmile"); ax.grid(alpha=0.3); ax.legend(fontsize=8)

        ax = self.axes[1, 0]
        ax.clear()
        ax.plot(r["grav"]["t_s"] / 60, r["grav"]["g_s"], color="#c0392b", lw=0.9,
                label="实测")
        ax.plot(r["grav"]["t_s"] / 60, r["g_ref_true_s"], color="#1a5276", lw=1.1,
                label="基准图(真值位置)")
        ax.plot(r["grav"]["t_s"] / 60, r["g_ref_ins_s"], color="#148f77", lw=0.9,
                ls="--", label="基准图(匹配位置)")
        ax.set_title("重力剖面"); ax.set_xlabel("时间 / min")
        ax.set_ylabel("mGal"); ax.grid(alpha=0.3); ax.legend(fontsize=8)

        ax = self.axes[1, 1]
        ax.clear()
        if r["tercom_surface"] is not None:
            surf, (ax_x, ax_y) = r["tercom_surface"], r["tercom_axes"]
            ax.imshow(np.log10(surf + 1e-6), origin="lower", cmap="viridis_r",
                      extent=[ax_x[0], ax_x[-1], ax_y[0], ax_y[-1]], aspect="auto")
            ax.set_title("TERCOM 代价面 log10(MSD)")
            ax.set_xlabel("东向偏移 / m"); ax.set_ylabel("北向偏移 / m")
        elif len(r["sitan_trace"]):
            ax.plot(r["sitan_trace_t"] / 60, np.sqrt(r["sitan_trace"] / 2),
                    color="#7d6608", lw=1.2)
            ax.set_title("SITAN 位置协方差 (1σ 等效)")
            ax.set_xlabel("时间 / min"); ax.set_ylabel("σ / m"); ax.grid(alpha=0.3)
        self.fig.tight_layout()
        self.canvas.draw()

        m = r["metrics"]
        algorithm = r["cfg"].match.algorithm
        converge_t = m["converge_t_s"]
        converged = converge_t is not None
        convergence = f"{converge_t:g} s" if converged else "未达到"
        scope = "收敛后" if converged else "全程"
        matched = m["matched_conv"] if converged else m["matched_all"]

        acceptance = "未统计"
        if m["n_match_try"]:
            acceptance = f"{m['match_rate']:.0%}（{m['n_match_ok']}/{m['n_match_try']}）"
        correlation = f"{m['mean_corr_ok']:.3f}" if m["n_match_ok"] else "未统计"

        lines = [
            f"测线：{r['line_name']}    算法：{algorithm}",
            f"纯惯导 RMS：{m['pure_ins']['rms_m']:.0f} m    "
            f"匹配后 RMS（{scope}）：{matched['rms_m']:.0f} m "
            f"({matched['rms_nm']:.3f} nmile)",
            f"{scope}最大误差：{matched['max_m']:.0f} m    "
            f"终点误差：{matched['final_m']:.0f} m    "
            f"精度提升：{m['improvement_ratio']:.1f} 倍",
        ]
        if algorithm == "sitan_bank":
            capture_t = r["bank_capture_t_s"]
            capture = f"{capture_t:g} s" if capture_t is not None else "未捕获"
            lines.append(f"捕获时刻：{capture}")
        lines.extend([
            f"首次满足收敛判据：{convergence}",
            f"匹配接受率：{acceptance}    平均相关系数：{correlation}",
        ])
        self.metrics_text.delete("1.0", "end")
        self.metrics_text.insert("end", "\n".join(lines))
        self.status.config(text="仿真完成")
        self.progress.config(value=100)
        self.btn_run.config(state="normal")

    # ------------------------------------------------------------ 导出
    def on_export_fig(self):
        if self.result is None:
            messagebox.showinfo("提示", "请先运行仿真。")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png", filetypes=[("PNG 图片", "*.png")])
        if path:
            self.fig.savefig(path, dpi=200, bbox_inches="tight")
            self.status.config(text=f"已导出 {Path(path).name}")

    def on_export_csv(self):
        if self.result is None:
            messagebox.showinfo("提示", "请先运行仿真。")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv", filetypes=[("CSV 数据", "*.csv")])
        if not path:
            return
        r = self.result
        data = np.column_stack([
            r["t"], r["x_true"], r["y_true"],
            r["x_true"] + r["dp_pure"][:, 0], r["y_true"] + r["dp_pure"][:, 1],
            r["x_true"] + r["dp_corr"][:, 0], r["y_true"] + r["dp_corr"][:, 1],
            r["err_pure"], r["err_corr"], r["grav"]["g_meas"]])
        np.savetxt(path, data, delimiter=",", fmt="%.4f",
                   header="t_s,x_true_m,y_true_m,x_ins_m,y_ins_m,"
                          "x_match_m,y_match_m,err_ins_m,err_match_m,g_meas_mgal",
                   comments="")
        self.status.config(text=f"已导出 {Path(path).name}")

    def on_reset(self):
        defaults = {
            self.p_speed: "7.5", self.p_dur: "7200", self.p_maperr: "1.0",
            self.p_mapseed: "20261206", self.p_ie: "3000", self.p_in: "-2800",
            self.p_gb: "0.005", self.p_ab: "5", self.p_tilt: "20",
            self.p_noise: "1.5", self.p_gbias: "0.3", self.p_drift: "0.05",
            self.p_tau: "20", self.p_samp: "10", self.p_win: "900",
            self.p_upd: "60", self.p_rad: "5000", self.p_corr: "0.70",
        }
        for field, val in defaults.items():
            field.var.set(val)
        self.algo_var.set("combined")
        self.status.config(text="已恢复默认参数")


def main():
    app = GravityMatchingApp()
    app.mainloop()


if __name__ == "__main__":
    main()
