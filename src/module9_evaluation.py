"""
Module 9: 评估指标与驱动因子分析 (修复版)
========================================
For study outputs, SOC-stock inputs are in Mg C ha⁻¹ and 29 and 61
are evaluation cutoffs, not weights for the main model's training loss.
Legacy fold-score and deep-layer helpers are not used to derive the
manuscript's pixel-wise ten-fold prediction SD.
========================================
"""

import numpy as np
from typing import Dict, Optional
import json
import os


# ============================================================
# 1. 分区间精度评估
# ============================================================

def compute_metrics(pred: np.ndarray,
                    target: np.ndarray) -> Dict:
    """
    计算基础评估指标

    返回: RMSE, R², MAE, RPIQ, Bias
    """
    pred = pred.flatten()
    target = target.flatten()
    n = len(pred)
    if n < 3:
        return {"n": n, "RMSE": np.nan, "R2": np.nan,
                "MAE": np.nan, "RPIQ": np.nan, "Bias": np.nan}

    residuals = pred - target
    rmse = np.sqrt(np.mean(residuals ** 2))
    mae = np.mean(np.abs(residuals))
    bias = np.mean(residuals)
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((target - target.mean()) ** 2) + 1e-10
    r2 = 1 - ss_res / ss_tot
    q75, q25 = np.percentile(target, [75, 25])
    rpiq = (q75 - q25) / (rmse + 1e-10)

    return {
        "n": n,
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
        "MAE": round(mae, 4),
        "RPIQ": round(rpiq, 4),
        "Bias": round(bias, 4),
    }


def compute_metrics_by_zone(pred: np.ndarray,
                             target: np.ndarray,
                             low_thr: float = 29.0,
                             high_thr: float = 61.0) -> Dict:
    """
    分区间评估 (低/中/高SOC区段)

    参数:
        pred: [N] 预测值
        target: [N] 真实值
        low_thr: 表层 SOC 储量评估的低值阈值 (Mg C ha⁻¹)，默认 29.0
        high_thr: 表层 SOC 储量评估的高值阈值 (Mg C ha⁻¹)，默认 61.0

    返回:
        dict, 键为 'overall','low','mid','high'
    """
    pred = pred.flatten()
    target = target.flatten()

    zones = {
        "overall": np.ones(len(target), dtype=bool),
        "low": target < low_thr,
        "mid": (target >= low_thr) & (target < high_thr),
        "high": target >= high_thr,
    }

    results = {}
    for zone_name, mask in zones.items():
        if mask.sum() < 3:
            results[zone_name] = {"n": int(mask.sum()), "note": "样本不足"}
            continue
        results[zone_name] = compute_metrics(pred[mask], target[mask])

    return results


def compute_metrics_by_region(pred: np.ndarray,
                               target: np.ndarray,
                               region: np.ndarray) -> Dict:
    """
    按区域(中国/美国)分别评估

    参数:
        region: [N] 0=US, 1=CN
    """
    results = {}
    results["overall"] = compute_metrics(pred, target)
    for r_code, r_name in [(0, "US"), (1, "CN")]:
        mask = region == r_code
        if mask.sum() >= 3:
            results[r_name] = compute_metrics(pred[mask], target[mask])
    return results


# ============================================================
# 2. 物理一致性检查
# ============================================================

def check_physical_consistency(soc_20: np.ndarray,
                                soc_100: np.ndarray) -> Dict:
    """
    检查物理约束: SOC₁₀₀ ≥ SOC₂₀

    返回:
        dict: 违反数、违反率、平均违反幅度等
    """
    soc_20 = soc_20.flatten()
    soc_100 = soc_100.flatten()

    violations = soc_100 < soc_20
    n_violations = int(violations.sum())
    n_total = len(soc_20)
    violation_rate = n_violations / n_total if n_total > 0 else 0

    violation_magnitudes = np.maximum(0, soc_20 - soc_100)

    return {
        "n_total": n_total,
        "n_violations": n_violations,
        "violation_rate": f"{violation_rate:.2%}",
        "satisfaction_rate": f"{1 - violation_rate:.2%}",
        "mean_violation_mag": round(float(violation_magnitudes.mean()), 4),
        "max_violation_mag": round(float(violation_magnitudes.max()), 4),
    }


# ============================================================
# 3. 交叉验证不确定性
# ============================================================

def compute_cv_uncertainty(fold_predictions: list) -> Dict:
    """
    从K折交叉验证的预测结果计算不确定性

    参数:
        fold_predictions: list of dict, 每个dict含:
            'pred_soc20': [N_fold], 'target_soc20': [N_fold],
            'pred_soc100': [N_fold], 'target_soc100': [N_fold]

    返回:
        dict: 各折RMSE、均值、标准差
    """
    rmse_20_list = []
    rmse_100_list = []
    r2_20_list = []

    for fold in fold_predictions:
        m20 = compute_metrics(fold["pred_soc20"], fold["target_soc20"])
        rmse_20_list.append(m20["RMSE"])
        r2_20_list.append(m20["R2"])

        if "pred_soc100" in fold and "target_soc100" in fold:
            p100 = fold["pred_soc100"]
            t100 = fold["target_soc100"]
            if len(p100) > 3:
                m100 = compute_metrics(p100, t100)
                rmse_100_list.append(m100["RMSE"])

    return {
        "n_folds": len(fold_predictions),
        "rmse_20_mean": round(float(np.mean(rmse_20_list)), 4),
        "rmse_20_std": round(float(np.std(rmse_20_list)), 4),
        "rmse_20_folds": rmse_20_list,
        "r2_20_mean": round(float(np.mean(r2_20_list)), 4),
        "r2_20_std": round(float(np.std(r2_20_list)), 4),
        "rmse_100_mean": round(float(np.mean(rmse_100_list)), 4)
            if rmse_100_list else None,
        "rmse_100_std": round(float(np.std(rmse_100_list)), 4)
            if rmse_100_list else None,
    }


# ============================================================
# 4. SHAP特征重要性分析
# ============================================================

def shap_analysis(model, sample_spatial, sample_climate,
                  feature_names: list = None,
                  n_background: int = 100,
                  device: str = "cuda"):
    """
    使用SHAP进行特征重要性分析

    注意: 需要 pip install shap
    """
    try:
        import shap
    except ImportError:
        print("请安装shap: pip install shap")
        return None

    import torch

    model.eval()
    model.to(device)

    N = sample_spatial.shape[0]
    n_channels = sample_spatial.shape[1]   # ★ 动态获取，不硬编码31
    patch_h = sample_spatial.shape[2]
    patch_w = sample_spatial.shape[3]
    sp_flat = sample_spatial.reshape(N, -1)
    cl_flat = sample_climate.reshape(N, -1)
    X = np.concatenate([sp_flat, cl_flat], axis=1)

    n_spatial = sp_flat.shape[1]

    def predict_fn(x_np):
        sp = torch.FloatTensor(
            x_np[:, :n_spatial].reshape(-1, n_channels, patch_h, patch_w)).to(device)
        cl = torch.FloatTensor(
            x_np[:, n_spatial:].reshape(-1, 12, 2)).to(device)
        with torch.no_grad():
            soc_s, _ = model(sp, cl)
        return soc_s.cpu().numpy().flatten()

    bg_idx = np.random.choice(N, min(n_background, N), replace=False)
    background = X[bg_idx]

    explainer = shap.KernelExplainer(predict_fn, background)
    shap_values = explainer.shap_values(X[:min(200, N)])

    mean_abs = np.abs(shap_values).mean(axis=0)

    channel_importance = {}
    patch_pixels = patch_h * patch_w   # ★ 动态计算
    for c in range(n_channels):
        start = c * patch_pixels
        end = (c + 1) * patch_pixels
        channel_importance[f"spatial_ch{c}"] = float(mean_abs[start:end].mean())

    for i in range(24):
        month = i // 2 + 1
        var = "TAVG" if i % 2 == 0 else "PR"
        channel_importance[f"climate_{var}_M{month:02d}"] = \
            float(mean_abs[n_spatial + i])

    sorted_imp = dict(sorted(
        channel_importance.items(),
        key=lambda x: x[1], reverse=True
    ))

    return sorted_imp


# ============================================================
# 5. 结果汇总与输出
# ============================================================

def print_evaluation_report(results: Dict, title: str = "评估报告"):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

    for zone_name, metrics in results.items():
        print(f"\n  [{zone_name.upper()}]")
        for key, val in metrics.items():
            print(f"    {key}: {val}")


def save_evaluation_results(results: Dict,
                             path: str = "./outputs/evaluation.json"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"评估结果已保存: {path}")


# ============================================================
# 入口
# ============================================================

if __name__ == "__main__":
    np.random.seed(42)
    N = 500
    target = np.random.lognormal(3, 0.5, N)
    pred = target + np.random.randn(N) * 5

    # ★ 使用与训练一致的阈值 29/61
    results = compute_metrics_by_zone(pred, target)  # 默认就是 29/61
    print_evaluation_report(results, "SOC₂₀ 分区间评估 (阈值 29/61)")

    # 物理一致性
    soc_20 = target
    soc_100 = target * 1.5 + np.random.randn(N) * 3
    phys = check_physical_consistency(soc_20, soc_100)
    print(f"\n物理一致性: {phys}")
