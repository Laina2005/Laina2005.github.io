"""重力匹配算法：TERCOM（批处理相关）与 SITAN（扩展卡尔曼滤波）。

TERCOM（Terrain Contour Matching，地形轮廓匹配）：
  在滑动时间窗内积累实测重力序列，对搜索域内每个候选位置偏移，
  计算基准图序列与实测序列的去均值均方差（等价于最大化相关），
  取极小点为惯导误差估计；粗-细两级搜索 + 抛物线亚格网插值；
  以相关系数、序列标准差、跳变三重门限剔除不可靠匹配。

SITAN（Sandia Inertial Terrain-Aided Navigation）：
  以惯导误差状态为状态量、重力残差（实测 - 基准图在惯导位置处的值）
  为量测、基准图梯度为量测雅可比，构成扩展卡尔曼滤波；
  状态中增广重力仪偏置以吸收常值偏差；闭环反馈修正惯导。
"""
import time
import numpy as np

from .config import MatchConfig
from .environment import OMEGA_S


# ------------------------------------------------------------------ TERCOM
_I7 = np.eye(7)


class TERCOMMatcher:
    """TERCOM 批处理相关匹配器。

    代价函数取原始均方差 MSD = mean((g_meas - g_ref)^2)：
    重力仪偏置与基准图常值偏差量级小于 1 mGal，保留绝对电平信息
    可显著抑制平滑序列的虚假相关峰；偏置估计量另行输出并设门限。
    窗口内惯导误差按“窗末偏移 + 线性漂移率”建模，漂移率由最近两次
    被接受的修正估计，补偿舒勒振荡与长期漂移造成的窗内误差变化。
    连续拒绝 3 次后自动扩大搜索半径重捕获，接受后恢复默认半径。
    """

    def __init__(self, gmap, cfg: MatchConfig):
        self.gmap = gmap
        self.cfg = cfg
        # 历史量均以“惯导总误差”绝对坐标系记录（累计修正量 + 本次残余估计），
        # 避免闭环修正后坐标系跳变导致跳变门限误判。
        self.prev_total = None
        self.prev2_total = None
        self.prev_t = None
        self.prev2_t = None
        self.reject_streak = 0
        self.search_radius = cfg.search_radius_m
        self.last_surface = None     # 最近一次 MSD 面（供界面显示）
        self.last_axes = None

    def _drift_rate(self):
        """由最近两次被接受修正估计的惯导误差漂移率（m/s），限幅 ±0.25。"""
        if self.prev_total is None or self.prev2_total is None:
            return np.zeros(2)
        dt = self.prev_t - self.prev2_t
        if dt <= 0:
            return np.zeros(2)
        rate = (self.prev_total - self.prev2_total) / dt
        return np.clip(rate, -0.25, 0.25)

    def _cost_surface(self, xs_ins, ys_ins, g_meas, offsets, times=None):
        """计算偏移网格上的 MSD、相关系数与偏置估计。

        offsets: (M,2) 窗末候选惯导误差；候选真值位置 =
        惯导位置 - [偏移 + 漂移率*(t - t_end)]。
        返回 msd (M,), corr (M,), bias (M,)。
        """
        g = np.asarray(g_meas, dtype=float)
        g_c = g - g.mean()
        g_var = np.dot(g_c, g_c)
        if times is None:
            times = np.zeros(len(g))
        rate = self._drift_rate()
        dt_rel = (np.asarray(times, dtype=float) - times[-1])[None, :]
        cand_x = xs_ins[None, :] - offsets[:, 0][:, None] - rate[0] * dt_rel
        cand_y = ys_ins[None, :] - offsets[:, 1][:, None] - rate[1] * dt_rel
        ref = self.gmap.ref_gravity(cand_x, cand_y)
        diff = g[None, :] - ref
        bias = diff.mean(axis=1)
        msd = np.mean(diff ** 2, axis=1)          # 原始 MSD（含电平信息）
        ref_c = ref - ref.mean(axis=1, keepdims=True)
        denom = np.sqrt(np.sum(ref_c ** 2, axis=1) * g_var)
        corr = np.where(denom > 1e-12,
                        np.sum(ref_c * g_c[None, :], axis=1) / np.maximum(denom, 1e-12),
                        0.0)
        return msd, corr, bias

    @staticmethod
    def _grid(center, radius, step):
        ax = np.arange(center[0] - radius, center[0] + radius + 0.5 * step, step)
        ay = np.arange(center[1] - radius, center[1] + radius + 0.5 * step, step)
        gx, gy = np.meshgrid(ax, ay)
        return np.column_stack([gx.ravel(), gy.ravel()]), ax, ay

    @staticmethod
    def _parabolic(fm, f0, fp):
        """一维抛物线极小点偏移（以格距为单位），限幅 ±1。"""
        denom = fm - 2 * f0 + fp
        if abs(denom) < 1e-18:
            return 0.0
        return float(np.clip(0.5 * (fm - fp) / denom, -1.0, 1.0))

    def match(self, xs_ins, ys_ins, g_meas, center_offset, times=None,
              t_now=None, applied_corr=None):
        """执行一次 TERCOM 匹配。

        xs_ins/ys_ins: 窗口内惯导指示位置序列；g_meas: 同步实测重力序列；
        center_offset: 搜索中心（当前惯导误差先验，闭环下通常为 0 附近）；
        times: 窗口内各采样时刻（用于漂移补偿）；t_now: 窗末时刻；
        applied_corr: 本次匹配前累计已施加的修正量（用于总误差记账）。
        返回 dict(offset, corr, msd, bias, accepted, reason, elapsed_s)。
        """
        if applied_corr is None:
            applied_corr = np.zeros(2)
        t0 = time.perf_counter()
        cfg = self.cfg
        seq_std = float(np.std(g_meas))
        # ---- 粗搜索（半径自适应：连续拒绝后扩大重捕获）
        offs, ax, ay = self._grid(center_offset, self.search_radius, cfg.coarse_step_m)
        msd, corr, bias = self._cost_surface(xs_ins, ys_ins, g_meas, offs, times)
        i = int(np.argmin(msd))
        best = offs[i].copy()
        surf = msd.reshape(len(ay), len(ax))
        self.last_surface, self.last_axes = surf, (ax, ay)
        # ---- 细搜索
        offs2, ax2, ay2 = self._grid(best, cfg.coarse_step_m, cfg.fine_step_m)
        msd2, corr2, bias2 = self._cost_surface(xs_ins, ys_ins, g_meas, offs2, times)
        j = int(np.argmin(msd2))
        best = offs2[j].copy()
        best_msd, best_corr, best_bias = float(msd2[j]), float(corr2[j]), float(bias2[j])
        # ---- 抛物线亚格网插值
        surf2 = msd2.reshape(len(ay2), len(ax2))
        iy, ix = divmod(j, len(ax2))
        if 0 < ix < len(ax2) - 1:
            best[0] += self._parabolic(surf2[iy, ix - 1], surf2[iy, ix],
                                       surf2[iy, ix + 1]) * cfg.fine_step_m
        if 0 < iy < len(ay2) - 1:
            best[1] += self._parabolic(surf2[iy - 1, ix], surf2[iy, ix],
                                       surf2[iy + 1, ix]) * cfg.fine_step_m
        # ---- 质量门限：可观测性 / 相关性 / 偏置合理性 / 跳变
        # 跳变以总误差坐标系衡量：本次总误差估计与上次之差应与
        # 漂移率预测的增量相符，超出门限视为误匹配。
        total_est = applied_corr + best
        accepted, reason = True, "接受"
        if seq_std < cfg.min_seq_std_mgal:
            accepted, reason = False, f"序列标准差{seq_std:.2f}低于门限（弱可观测）"
        elif best_corr < cfg.corr_threshold:
            accepted, reason = False, f"相关系数{best_corr:.2f}低于门限"
        elif abs(best_bias) > 3.0:
            accepted, reason = False, f"偏置估计{best_bias:.2f} mGal 超限（疑似误匹配）"
        elif self.prev_total is not None:
            predicted = self.prev_total + self._drift_rate() * (
                float(t_now) - self.prev_t)
            if np.linalg.norm(total_est - predicted) > cfg.max_jump_m:
                accepted, reason = False, "修正跳变超限（疑似误匹配）"
        if accepted:
            self.prev2_total, self.prev2_t = self.prev_total, self.prev_t
            self.prev_total = total_est.copy()
            self.prev_t = float(t_now) if t_now is not None else self.prev_t
            self.reject_streak = 0
            self.search_radius = cfg.search_radius_m
        else:
            self.reject_streak += 1
            if self.reject_streak >= 3:
                self.search_radius = min(self.search_radius * 1.6, 9000.0)
        return {"offset": best, "corr": best_corr, "msd": best_msd,
                "bias": best_bias, "seq_std": seq_std, "accepted": accepted,
                "reason": reason, "elapsed_s": time.perf_counter() - t0,
                "search_radius": float(self.search_radius)}


# ------------------------------------------------------------------- SITAN
class SITANFilter:
    """SITAN 扩展卡尔曼滤波（闭环反馈式）。

    状态 x = [δx, δy, δvx, δvy, bx, by, bg]
      δx/δy 位置误差（惯导-真值），δv 速度误差，
      bx/by 等效加速度偏置，bg 重力仪偏置（含基准图常值偏差）。
    过程模型：δp' = δv；δv' = -ws^2 δp + b + w；偏置随机游走。
    量测：z = g_meas - G_ref(p_ins) ≈ -[gx, gy]·δp + bg + v。
    每次更新后将位置/速度误差估计反馈修正惯导并把对应状态置零
    （闭环 EKF），协方差保留。
    """

    def __init__(self, gmap, cfg: MatchConfig, dt_meas: float,
                 P0_pos: float = 3000.0):
        self.gmap = gmap
        self.cfg = cfg
        self.dt = dt_meas
        self.x = np.zeros(7)
        self.P = np.diag([P0_pos ** 2, P0_pos ** 2, 0.5 ** 2, 0.5 ** 2,
                          (5e-5) ** 2, (5e-5) ** 2, 1.0 ** 2])
        # 过程噪声：速度通道取较大值以吸收舒勒模型失配，
        # 偏置通道缓慢随机游走；位置通道另设协方差下限防过度自信
        self.Q = np.diag([0.0, 0.0,
                          (1.2e-4) ** 2 * dt_meas, (1.2e-4) ** 2 * dt_meas,
                          (3e-7) ** 2 * dt_meas, (3e-7) ** 2 * dt_meas,
                          (0.004) ** 2 * dt_meas])
        self.max_step_m = 800.0      # 单次位置修正限幅（信赖域）
        self.R = cfg.sitan_R_mgal2
        self.trace_hist = []
        self.innov_hist = []
        dt, ws2 = self.dt, OMEGA_S ** 2
        F = np.eye(7)
        F[0, 2] = dt; F[1, 3] = dt
        F[2, 0] = -ws2 * dt; F[3, 1] = -ws2 * dt
        F[2, 4] = dt; F[3, 5] = dt
        self._F = F
        self._H = np.zeros((1, 7)); self._H[0, 6] = 1.0

    def predict(self):
        F = self._F
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.Q

    def update(self, x_ins, y_ins, g_meas):
        """量测更新。返回 (位置误差估计, 速度误差估计, 新息, 是否接受)。"""
        g_ref_a, gx_a, gy_a = self.gmap.ref_gravity_and_gradient(
            np.array([x_ins]), np.array([y_ins]))
        gx, gy = float(gx_a[0]), float(gy_a[0])
        z = g_meas - float(g_ref_a[0])
        H = self._H
        H[0, 0] = -gx; H[0, 1] = -gy
        S = float(np.asarray(H @ self.P @ H.T).item()) + self.R
        innov = z - float(np.asarray(H @ self.x).item())
        self.innov_hist.append(innov)
        # 3σ 新息门限，防发散
        if abs(innov) > 3.0 * np.sqrt(S) and len(self.innov_hist) > 5:
            self.trace_hist.append(float(np.trace(self.P[:2, :2])))
            return np.zeros(2), np.zeros(2), innov, False
        K = (self.P @ H.T) / S
        self.x = self.x + (K[:, 0] * innov)
        I = _I7
        KH = K @ H
        self.P = (I - KH) @ self.P @ (I - KH).T + K * self.R @ K.T  # Joseph 形式
        # 位置协方差下限：梯度单方向观测下防滤波过度自信
        for i in (0, 1):
            if self.P[i, i] < 80.0 ** 2:
                self.P[i, i] = 80.0 ** 2
        dp_est = self.x[0:2].copy()
        dv_est = self.x[2:4].copy()
        # 单次修正限幅：线性化仅在局部成立，超限部分留待后续量测渐进修正
        nrm = np.linalg.norm(dp_est)
        if nrm > self.max_step_m:
            dp_est = dp_est * (self.max_step_m / nrm)
            self.x[0:2] = dp_est
        # 闭环反馈：估计量交由外部修正惯导，滤波器内对应状态置零
        self.x[0:4] = 0.0
        self.trace_hist.append(float(np.trace(self.P[:2, :2])))
        return dp_est, dv_est, innov, True

    def update_position(self, offset_est, sigma_m: float = 300.0):
        """TERCOM 位置伪量测融合（组合模式看门狗）。

        将 TERCOM 给出的残余位置误差估计作为二维位置量测送入 EKF，
        量测噪声按 TERCOM 估计精度取 sigma_m。EKF 依自身协方差自动
        加权：跟踪自信时 TERCOM 影响小，弱激励漂移时 TERCOM 主导，
        避免硬重置把批处理估计噪声注入连续跟踪。
        返回 (位置误差估计, 速度误差估计)。
        """
        # 融合前膨胀位置协方差：两次看门狗之间 EKF 模型失配持续累积，
        # 其协方差系统性偏乐观；膨胀后 TERCOM 伪量测获得合理权重
        for i in (0, 1):
            if self.P[i, i] < 350.0 ** 2:
                self.P[i, i] = 350.0 ** 2
        H = np.zeros((2, 7))
        H[0, 0] = 1.0; H[1, 1] = 1.0
        R = np.eye(2) * sigma_m ** 2
        z = np.asarray(offset_est, dtype=float)
        innov = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innov
        I = _I7
        KH = K @ H
        self.P = (I - KH) @ self.P @ (I - KH).T + K @ R @ K.T
        dp_est = self.x[0:2].copy()
        dv_est = self.x[2:4].copy()
        self.x[0:4] = 0.0
        return dp_est, dv_est


# -------------------------------------------------------------------- ICCP
class ICCPRefiner:
    """ICCP 等值线迭代精匹配（Kamgar-Parsi 1999；Bishop 2002）。

    输入为 TERCOM 粗匹配给出的初始偏移（或惯导轨迹本身），迭代：
      1) 对当前变换轨迹点，用梯度投影求其在实测值等值线上的最近点
         q = p - (G(p)-g_meas)/|grad G|^2 * grad G（一阶近似，迭代修正）；
      2) 以 SVD（Kabsch）求最优刚体变换（旋转+平移）；
      3) 更新轨迹，重复至代价收敛。
    输出窗末位置偏移估计与转角估计。梯度过小（平坦区）的点自动降权剔除。
    """

    def __init__(self, gmap, max_iter=30, tol_m=1.0, min_grad=0.0015):
        self.gmap = gmap
        self.max_iter = max_iter
        self.tol_m = tol_m
        self.min_grad = min_grad  # mGal/m，低于此梯度的点不提供约束

    @staticmethod
    def _kabsch(P, Q, w=None):
        """加权刚体变换 (R, t)：min sum w|R P + t - Q|^2。"""
        if w is None:
            w = np.ones(len(P))
        w = w / w.sum()
        pc = (P * w[:, None]).sum(axis=0); qc = (Q * w[:, None]).sum(axis=0)
        X = P - pc; Y = Q - qc
        M = (X * w[:, None]).T @ Y
        U, _, Vt = np.linalg.svd(M)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1
            R = Vt.T @ U.T
        t = qc - R @ pc
        return R, t

    def refine(self, xs_ins, ys_ins, g_meas, init_offset):
        """以 init_offset 为初值做 ICCP 精化。

        迭代目标为经典 ICCP 的点到等值线几何距离（梯度投影近似）；
        采用加权 Kabsch（梯度幅值+Huber 权重）、转角限幅与阻尼步长，
        保证几何代价单调下降。返回窗末偏移、转角与重力残差代价。
        """
        P0 = np.column_stack([np.asarray(xs_ins, float), np.asarray(ys_ins, float)])
        g = np.asarray(g_meas, float)
        R_tot = np.eye(2)
        t_tot = -np.asarray(init_offset, float)

        def geo_cost(R, t):
            P = P0 @ R.T + t
            gv = self.gmap.ref_gravity(P[:, 0], P[:, 1])
            gx, gy = self.gmap.ref_gradient(P[:, 0], P[:, 1])
            g2 = gx ** 2 + gy ** 2
            mask = g2 > self.min_grad ** 2
            if mask.sum() < 8:
                return np.inf, mask, gv, gx, gy, P
            d2 = ((gv[mask] - g[mask]) ** 2) / g2[mask]  # 投影距离平方
            return float(np.mean(d2)), mask, gv, gx, gy, P

        rot_ratio = 0.0
        prev_cost, mask, gv, gx, gy, P = geo_cost(R_tot, t_tot)
        n_used = int(mask.sum())
        it_done = 0
        max_rot = np.deg2rad(0.2)
        for it in range(self.max_iter):
            it_done = it + 1
            g2 = gx ** 2 + gy ** 2
            n_used = int(mask.sum())
            if n_used < 8:
                break
            resid = gv[mask] - g[mask]
            hub = 1.0 / np.maximum(1.0, np.abs(resid) / 1.5)
            w = hub * np.sqrt(g2[mask])
            Q = P.copy()
            coef = resid / g2[mask]
            Q[mask, 0] = P[mask, 0] - coef * gx[mask]
            Q[mask, 1] = P[mask, 1] - coef * gy[mask]
            # 旋转可观测性：梯度方向多样性不足（直航迹常见）时退化为纯平移精化，
            # 避免旋转自由度过拟合图误差与噪声（ICCP 直航迹退化，见 Bishop 2002）。
            ug = np.column_stack([gx[mask], gy[mask]]) / np.sqrt(g2[mask])[:, None]
            Gm = ug.T @ ug
            ev = np.linalg.eigvalsh(Gm)
            rot_ratio = float(ev[0] / max(ev[1], 1e-12))
            wm = w / w.sum()
            if rot_ratio > 0.12:
                R_cand, t_cand = self._kabsch(P0[mask], Q[mask], w)
                # 转角限幅（单步与总量）
                dR = R_cand @ R_tot.T
                ang = np.arctan2(dR[1, 0], dR[0, 0]) * 0.6  # 旋转收缩：航向先验
                tot_ang = np.arctan2(R_tot[1, 0], R_tot[0, 0]) + ang
                if abs(ang) > max_rot or abs(tot_ang) > np.deg2rad(1.0):
                    a = np.sign(ang) * min(abs(ang), max_rot)
                    a_tot = np.arctan2(R_tot[1, 0], R_tot[0, 0]) + a
                    a_tot = float(np.clip(a_tot, -np.deg2rad(1.0), np.deg2rad(1.0)))
                    R_cand = np.array([[np.cos(a_tot), -np.sin(a_tot)],
                                       [np.sin(a_tot), np.cos(a_tot)]])
                    t_cand = (Q[mask] * wm[:, None]).sum(axis=0) - R_cand @ (P0[mask] * wm[:, None]).sum(axis=0)
            else:
                R_cand = R_tot.copy()
                t_cand = (Q[mask] * wm[:, None]).sum(axis=0) - R_cand @ (P0[mask] * wm[:, None]).sum(axis=0)
            # 阻尼步长：几何代价不降则减半
            accepted = False
            for damp in (1.0, 0.5, 0.25, 0.125):
                if damp == 1.0:
                    R_try, t_try = R_cand, t_cand
                else:
                    dR = R_cand @ R_tot.T
                    a = np.arctan2(dR[1, 0], dR[0, 0]) * damp
                    Rd = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
                    R_try = Rd @ R_tot
                    t_try = t_tot + damp * (t_cand - t_tot)
                new_cost, mask2, gv2, gx2, gy2, P2 = geo_cost(R_try, t_try)
                if new_cost < prev_cost:
                    accepted = True
                    break
            if not accepted:
                break
            R_tot, t_tot = R_try, t_try
            if prev_cost - new_cost < 0.05:  # m^2 量级收敛
                prev_cost, mask, gv, gx, gy, P = new_cost, mask2, gv2, gx2, gy2, P2
                break
            prev_cost, mask, gv, gx, gy, P = new_cost, mask2, gv2, gx2, gy2, P2
        p_end_true = R_tot @ P0[-1] + t_tot
        offset = P0[-1] - p_end_true
        angle = float(np.rad2deg(np.arctan2(R_tot[1, 0], R_tot[0, 0])))
        gv_end = self.gmap.ref_gravity(P[:, 0], P[:, 1])
        gcost = float(np.mean((gv_end[mask] - g[mask]) ** 2)) if n_used else np.inf
        return {"offset": offset, "angle_deg": angle,
                "cost_mgal2": gcost, "geo_cost_m2": prev_cost,
                "n_iter": it_done, "n_used": n_used,
                "rot_ratio": rot_ratio if n_used >= 8 else 0.0}


# ------------------------------------------------------- Parallel SITAN bank
class SITANBank:
    """并行 SITAN 滤波器组捕获（MMAE 思想；SWRS 判据见 Wang 2017）。

    在惯导不确定域内布设格网假设偏移，每个假设对应一个 EKF（误差状态，
    开环估计总误差，不反馈）；逐量测更新并计算平滑加权残差平方 SWRS；
    当最优滤波器显著优于次优（H 判据）且 SWRS 足够小时宣布捕获，
    返回其误差估计供外部切换单滤波器闭环跟踪。
    状态与 SITANFilter 一致：[dx, dy, dvx, dvy, bx, by, bg]，
    量测 z = g_meas - G_ref(p_ins_raw) ≈ -grad·dp + bg + v，
    其中 p_ins_raw 为未经修正的惯导指示位置。
    """

    def __init__(self, gmap, cfg: MatchConfig, dt_meas: float,
                 grid_half_m=3600.0, grid_step_m=1200.0, alpha=0.08):
        self.gmap = gmap
        self.cfg = cfg
        self.dt = dt_meas
        self.alpha = alpha
        ax = np.arange(-grid_half_m, grid_half_m + 1, grid_step_m)
        gx, gy = np.meshgrid(ax, ax)
        hyps = np.column_stack([gx.ravel(), gy.ravel()])
        self.hyps = hyps
        n = len(hyps)
        self.n = n
        self.X = np.zeros((n, 7))
        self.X[:, 0:2] = hyps
        self.P = np.zeros((n, 7, 7))
        P0 = np.diag([600.0 ** 2, 600.0 ** 2, 0.5 ** 2, 0.5 ** 2,
                      (5e-5) ** 2, (5e-5) ** 2, 1.0 ** 2])
        self.P[:] = P0
        self.Q = np.diag([0.0, 0.0,
                          (6e-4) ** 2 * dt_meas, (6e-4) ** 2 * dt_meas,
                          (2e-6) ** 2 * dt_meas, (2e-6) ** 2 * dt_meas,
                          (0.004) ** 2 * dt_meas])
        self.R = cfg.sitan_R_mgal2
        self._cap_streak = 0
        dt = dt_meas
        self._Fmat = np.eye(7)
        self._Fmat[0, 2] = dt; self._Fmat[1, 3] = dt
        self._Fmat[2, 4] = dt; self._Fmat[3, 5] = dt
        self._I7 = np.eye(7)
        self.swrs = np.ones(n)
        self.n_updates = 0
        self.captured = False
        self.capture_idx = None
        self.excluded = set()

    def exclude(self, idx):
        """把被独立校核否定的假设排除出捕获竞争（误捕获防护）。"""
        self.excluded.add(int(idx))
        self.swrs[int(idx)] = 1e9

    def reset_capture(self):
        self.captured = False
        self.capture_idx = None
        self._cap_streak = 0

    def _F(self):
        # 滤波器组估计的是总误差 dp=dp_const+drift+dp_s：舒勒耦合只作用于
        # dp_s 分量，对总误差施加 -ws^2*dp 会引入虚假振荡，故此处不含舒勒项，
        # dp_s 的缓慢变化由速度/偏置状态与量测跟踪吸收。
        return self._Fmat

    def step(self, x_ins_raw, y_ins_raw, g_meas):
        """一次量测更新（逐滤波器非线性新息）。返回 (是否捕获, 最优误差估计, 诊断)。"""
        F = self._F()
        self.X = self.X @ F.T
        self.P = F @ self.P @ F.T + self.Q
        # 逐滤波器在自身估计真值位置处线性化：
        # innov_i = g_meas - G_ref(p_raw - dp_i) - bg_i
        px = x_ins_raw - self.X[:, 0]
        py = y_ins_raw - self.X[:, 1]
        g_pred, gx, gy = self.gmap.ref_gravity_and_gradient(px, py)
        H = np.zeros((self.n, 7))
        H[:, 0] = -gx; H[:, 1] = -gy; H[:, 6] = 1.0
        PHt = np.einsum("nij,nj->ni", self.P, H)
        S = np.einsum("ni,ni->n", H, PHt) + self.R
        innov = g_meas - g_pred - self.X[:, 6]
        K = PHt / S[:, None]
        step = K * innov[:, None]
        # 单步位置修正限幅（信赖域，与单滤波器一致）
        sn = np.linalg.norm(step[:, 0:2], axis=1)
        scale = np.minimum(1.0, 800.0 / np.maximum(sn, 1e-9))
        step = step * scale[:, None]
        self.X = self.X + step
        KH = K[:, :, None] * H[:, None, :]
        A = self._I7[None] - KH
        self.P = A @ self.P @ A.transpose(0, 2, 1) + (K * self.R)[:, :, None] * K[:, None, :]
        # 位置协方差下限，防过度自信
        self.P[:, 0, 0] = np.maximum(self.P[:, 0, 0], 80.0 ** 2)
        self.P[:, 1, 1] = np.maximum(self.P[:, 1, 1], 80.0 ** 2)
        # SWRS
        wrs = innov ** 2 / S
        self.swrs = self.alpha * wrs + (1 - self.alpha) * self.swrs
        for _i in self.excluded:
            self.swrs[_i] = 1e9
        self.n_updates += 1
        order = np.argsort(self.swrs)
        best, second = order[0], order[1]
        Hcrit = (self.swrs[second] - self.swrs[best]) / max(self.swrs[best], 1e-9)
        diag = {"best_idx": int(best), "swrs_best": float(self.swrs[best]),
                "swrs_second": float(self.swrs[second]), "H": float(Hcrit),
                "hyp_best": self.hyps[best].tolist()}
        if self.n_updates >= 25 and Hcrit > 0.6 and self.swrs[best] < 2.0:
            self._cap_streak += 1
        else:
            self._cap_streak = 0
        if not self.captured and self._cap_streak >= 3:
            self.captured = True
            self.capture_idx = int(best)
        dp_est = self.X[best, 0:2].copy()
        return self.captured, dp_est, diag
