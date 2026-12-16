"""核心正确性自检（无界面，运行：python tests_core.py）。

覆盖：地图插值一致性、TERCOM 已知偏移恢复、SITAN 小初值收敛、
全仿真指标达标、随机种子可复现性。全部通过输出 PASS。
"""
import numpy as np

from gravity_nav.config import SimConfig
from gravity_nav.gravity_map import GravityMap
from gravity_nav.matching import TERCOMMatcher
from gravity_nav.simulation import run_simulation


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")
    return bool(cond)


def main():
    ok = True
    cfg = SimConfig()
    gm = GravityMap(cfg.map)

    # 1) 插值：在格网点上插值应等于格网值
    xs = gm.x[::37]
    ys = gm.y[::41]
    X, Y = np.meshgrid(xs, ys)
    vals = gm.true_gravity(X.ravel(), Y.ravel()).reshape(X.shape)
    ref = gm.true_field[::41, :][:, ::37]
    ok &= check("地图格网点插值一致", np.allclose(vals, ref, atol=1e-9),
                f"maxdiff={np.abs(vals-ref).max():.2e}")

    # 2) TERCOM 已知偏移恢复（无噪声）
    t = np.arange(0, 1200, 10.0)
    x_true = 80_000 + 4.0 * t
    y_true = 60_000 + 5.0 * t
    g = gm.ref_gravity(x_true, y_true)
    off_true = np.array([2200.0, -1800.0])
    m = TERCOMMatcher(gm, cfg.match)
    r = m.match(x_true + off_true[0], y_true + off_true[1], g,
                np.zeros(2), times=t, t_now=t[-1])
    err = np.linalg.norm(r["offset"] - off_true)
    ok &= check("TERCOM 已知偏移恢复", err < 120,
                f"est={r['offset']} err={err:.0f} m corr={r['corr']:.4f}")

    # 3) 全仿真：TERCOM 测线1 指标达标
    r1 = run_simulation(SimConfig())
    m1 = r1["metrics"]
    ok &= check("TERCOM 测线1 收敛后 RMS < 600 m",
                m1["matched_conv"]["rms_m"] < 600,
                f"RMS={m1['matched_conv']['rms_m']:.0f} m")
    ok &= check("纯惯导 RMS > 3000 m（误差模型量级正确）",
                m1["pure_ins"]["rms_m"] > 3000,
                f"RMS={m1['pure_ins']['rms_m']:.0f} m")

    # 4) SITAN 小初值收敛
    c = SimConfig(); c.match.algorithm = "sitan"
    c.ins.init_err_e_m *= 0.3; c.ins.init_err_n_m *= 0.3
    r2 = run_simulation(c)
    ok &= check("SITAN 小初值（0.66 nmile）收敛 RMS < 400 m",
                r2["metrics"]["matched_conv"]["rms_m"] < 400,
                f"RMS={r2['metrics']['matched_conv']['rms_m']:.0f} m")

    # 5) 组合算法优于 TERCOM（测线1）
    c = SimConfig(); c.match.algorithm = "combined"
    r3 = run_simulation(c)
    ok &= check("组合算法 RMS 优于 TERCOM",
                r3["metrics"]["matched_conv"]["rms_m"]
                < m1["matched_conv"]["rms_m"],
                f"combined={r3['metrics']['matched_conv']['rms_m']:.0f} m "
                f"tercom={m1['matched_conv']['rms_m']:.0f} m")

    # 6) 可复现性：同种子两次运行结果一致
    ra = run_simulation(SimConfig())
    rb = run_simulation(SimConfig())
    ok &= check("随机种子可复现",
                np.allclose(ra["err_corr"], rb["err_corr"]))

    # 7) 并行 SITAN 大初值捕获（2.2 nmile）
    c = SimConfig(); c.match.algorithm = "sitan_bank"
    r4 = run_simulation(c)
    ok &= check("并行 SITAN 大初值捕获且 RMS < 300 m",
                r4["bank_capture_t_s"] is not None
                and r4["metrics"]["matched_conv"]["rms_m"] < 300,
                f"capture={r4['bank_capture_t_s']} s "
                f"RMS={r4['metrics']['matched_conv']['rms_m']:.0f} m")

    # 8) TERCOM+ICCP 航向误差场景不劣于 TERCOM
    ch = SimConfig(); ch.ins.heading_bias_deg = 0.35
    ch.ins.heading_drift_deg_h = 0.06; ch.match.algorithm = "tercom"
    rh_t = run_simulation(ch)
    ch.match.algorithm = "tercom_iccp"
    rh_i = run_simulation(ch)
    ok &= check("TERCOM+ICCP 航向误差场景优于 TERCOM",
                rh_i["metrics"]["matched_conv"]["rms_m"]
                < rh_t["metrics"]["matched_conv"]["rms_m"],
                f"iccp={rh_i['metrics']['matched_conv']['rms_m']:.0f} m "
                f"tercom={rh_t['metrics']['matched_conv']['rms_m']:.0f} m")

    # 9) 留出验证回归：换地图种子（曾出现误捕获）并行 SITAN 仍成功
    c = SimConfig(); c.match.algorithm = "sitan_bank"; c.map.seed = 20261207
    r5 = run_simulation(c)
    ok &= check("换图种子并行 SITAN 捕获校核生效 (RMS < 500 m)",
                r5["bank_capture_t_s"] is not None
                and r5["metrics"]["matched_conv"]["rms_m"] < 500,
                f"capture={r5['bank_capture_t_s']} s "
                f"RMS={r5['metrics']['matched_conv']['rms_m']:.0f} m")

    print("\nALL PASS" if ok else "\nSOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
