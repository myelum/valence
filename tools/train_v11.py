#!/usr/bin/env python3
"""
VALENCE v1.1 Controlled Trainer & Exact VALENCE1 Quantizer (`tools/train_v11.py`).

Trains both VALENCE Small (52,810 B / 51.57 KiB: MLP + 512x6 SymmetricTree ODT) and
VALENCE Nano (7,742 B / 7.56 KiB: MLP-only) strictly on ApacheJIT DEV9* (zero test/eval data):
  1. Applies Rule 0a label-hole hygiene on DEV9.
  2. Builds a 5-fold out-of-fold ensemble teacher (CatBoost + LightGBM + Ridge-LR with b_proj).
  3. Trains a 184 -> 32 ReLU^2 -> 1 MLP with Straight-Through Estimator (STE) int8 QAT matching
     Rust `standardize_q10_to_q8` and `eval_mlp_prestd` bit-for-bit.
  4. Trains a 512-tree depth-6 CatBoost SymmetricTree forest and quantizes centered leaves to
     int8 matching Rust `eval_odt_forest` bit-for-bit.
  5. Fits leak-free logistic fusion and SEPARATE Small & Nano 256-knot monotone PAVA isotonic
     LUTs (with `span_q16 % 255 == 0`) on the chronological DEV9* temporal-10% holdout, then
     refits final student models on 100% DEV9* aligned to the holdout-calibrated scale.
  6. Writes `.valence1` binaries (with `FLAG_FEATSET_V11` bound when `--featureset v11`) and
     verifies `valence inspect` + 0-LSB byte-exact parity against `valence score-batch-i16`
     under both `--calib step` and `--calib interp`.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import struct
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostClassifier, Pool
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

VALENCE1_MAGIC = b"VALENCE1"
VALENCE1_VERSION = 1
FLAG_HAS_MLP = 1 << 0
FLAG_HAS_ODT = 1 << 1
FLAG_HAS_VOCAB = 1 << 2
FLAG_FEATSET_V11 = 1 << 3
ACT_RELU2 = 1


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sigmoid_np(z: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(z, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def logit_scalar(p: float) -> float:
    c = min(max(float(p), 1e-5), 1.0 - 1e-5)
    return math.log(c / (1.0 - c))


def fast_auc(scores: np.ndarray, y: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    ranks = rankdata(scores, method="average")
    r1 = float(ranks[y == 1].sum())
    return float((r1 - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def macro_auc(scores: np.ndarray, y: np.ndarray, pidx: np.ndarray, pnames: list[str]):
    per_p = {}
    for i, nm in enumerate(pnames):
        m = pidx == i
        if y[m].sum() > 0 and y[m].sum() < m.sum():
            per_p[nm] = round(fast_auc(scores[m], y[m]), 6)
    return round(float(np.mean(list(per_p.values()))), 6), per_p


def prob_metrics(probs: np.ndarray, y: np.ndarray) -> dict:
    p = np.asarray(probs, dtype=np.float64)
    yb = np.asarray(y, dtype=np.float64)
    acc = float(np.mean((p >= 0.5) == (yb >= 0.5)))
    brier = float(np.mean((p - yb) ** 2))
    ds = 50.0 * (1.0 + acc - brier)
    return {"acc": round(acc, 6), "brier": round(brier, 6), "ds": round(ds, 3)}


# =============================================================================
# EXACT RUST INTEGER ARITHMETIC SIMULATORS (0-LSB VERIFIED)
# =============================================================================
def fit_standardizer_q10_to_q8(x_q10_tr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xf = x_q10_tr.astype(np.float64)
    mu_q10 = np.clip(np.rint(xf.mean(axis=0)), -32768, 32767).astype(np.int16)
    sd_f = np.maximum(xf.std(axis=0), 16.0)
    # (sd * inv_sd) >> 18 == 256 (1.0 std in Q8)
    inv_sd_q16 = np.clip(np.rint((256.0 * (1 << 18)) / sd_f), 1, (1 << 30)).astype(np.int32)
    return mu_q10, inv_sd_q16


def standardize_q10_to_q8_np(x_q10: np.ndarray, mu_q10: np.ndarray, inv_sd_q16: np.ndarray) -> np.ndarray:
    diff = x_q10.astype(np.int64) - mu_q10.astype(np.int64)[None, :]
    prod = diff * inv_sd_q16.astype(np.int64)[None, :]
    rounded = (prod + (1 << 17)) >> 18
    return np.clip(rounded, -2048, 2047).astype(np.int16)


def eval_mlp_prestd_np(x_std_q8: np.ndarray, mlp_spec: dict) -> tuple[np.ndarray, np.ndarray]:
    x = x_std_q8.astype(np.int64)
    w1 = mlp_spec["w1_i8"].astype(np.int64)  # (32, 184)
    b1 = mlp_spec["b1_i32"].astype(np.int64)  # (32,)
    acc = x @ w1.T + b1[None, :]
    relu = np.maximum(acc, 0)
    req_shift = int(mlp_spec["req_shift"])
    req_mul = int(mlp_spec["req_mul"])
    half1 = (1 << (req_shift - 1)) if req_shift > 0 else 0
    q = np.clip((relu * req_mul + half1) >> req_shift, 0, 255)
    q2 = np.clip((q * q) >> 8, 0, 255)

    w2 = mlp_spec["out_w_i8"].astype(np.int64)  # (32,)
    b2 = int(mlp_spec["out_b_i32"])
    raw = (q2 @ w2 + b2).astype(np.int32)
    out_shift = int(mlp_spec["out_shift"])
    out_mul = int(mlp_spec["out_mul"])
    half_o = (1 << (out_shift - 1)) if out_shift > 0 else 0
    q16 = np.clip(
        (raw.astype(np.int64) * out_mul + half_o) >> out_shift,
        -2147483648,
        2147483647,
    ).astype(np.int32)
    return raw, q16


def eval_odt_forest_np(x_q10: np.ndarray, odt_spec: dict) -> tuple[np.ndarray, np.ndarray]:
    n = x_q10.shape[0]
    raw = np.zeros(n, dtype=np.int64)
    for fcols, thrs, leaves in odt_spec["trees"]:
        idx = np.zeros(n, dtype=np.int64)
        for fc, th in zip(fcols, thrs):
            idx = (idx << 1) | (x_q10[:, fc] > th).astype(np.int64)
        raw += leaves[idx].astype(np.int64)
    raw_i32 = np.clip(raw, -2147483648, 2147483647).astype(np.int32)
    scale_shift = int(odt_spec["scale_shift"])
    scale_mul = int(odt_spec["scale_mul"])
    base_q16 = int(odt_spec["base_q16"])
    half = (1 << (scale_shift - 1)) if scale_shift > 0 else 0
    scaled = (raw_i32.astype(np.int64) * scale_mul + half) >> scale_shift
    q16 = np.clip(base_q16 + scaled, -2147483648, 2147483647).astype(np.int32)
    return raw_i32, q16


def fuse_q16_np(mlp_q16: np.ndarray, odt_q16: np.ndarray, fusion: dict) -> np.ndarray:
    tm = ((mlp_q16.astype(np.int64) - int(fusion["mlp_mu_q16"])) * int(fusion["mlp_w_q16"])) >> 16
    to = ((odt_q16.astype(np.int64) - int(fusion["odt_mu_q16"])) * int(fusion["odt_w_q16"])) >> 16
    tot = int(fusion["bias_q16"]) + tm + to
    return np.clip(tot, -2147483648, 2147483647).astype(np.int32)


def calib_lookup_step_np(score_q16: np.ndarray, calib: dict) -> np.ndarray:
    lo = int(calib["lo_q16"])
    span = int(calib["span_q16"])
    lut = np.asarray(calib["lut_u16"], dtype=np.uint16)
    hi = lo + span
    s = np.clip(score_q16.astype(np.int64), lo, hi)
    # Match Rust integer division truncating toward zero (num >= 0 here, so // == /).
    idx = np.clip(((s - lo) * 255) // span, 0, 255)
    return lut[idx]


def calib_lookup_interp_np(score_q16: np.ndarray, calib: dict) -> np.ndarray:
    lo = int(calib["lo_q16"])
    span = int(calib["span_q16"])
    lut = np.asarray(calib["lut_u16"], dtype=np.int64)
    hi = lo + span
    first = int(lut[0])
    last = int(lut[255])
    k = max(span // 8, 1)
    cap = (last + 65535) // 2
    floor_v = first // 2

    out = np.empty(len(score_q16), dtype=np.uint16)
    s_arr = score_q16.astype(np.int64)
    for r, s in enumerate(s_arr):
        sv = int(s)
        if sv >= hi:
            d = sv - hi
            out[r] = int(last + ((cap - last) * d) // (d + k))
        elif sv <= lo:
            d = lo - sv
            out[r] = int(first - ((first - floor_v) * d) // (d + k))
        else:
            idx = ((sv - lo) * 255) // span
            x0 = lo + (idx * span + 254) // 255
            x1 = lo + ((idx + 1) * span + 254) // 255
            dx = max(x1 - x0, 1)
            ds = min(max(sv - x0, 0), dx)
            a = int(lut[idx])
            b = int(lut[idx + 1])
            out[r] = int(a + ((b - a) * ds + (dx >> 1)) // dx)
    return out


# =============================================================================
# 1. LEAK-FREE 5-FOLD OUT-OF-FOLD TEACHER (STRICTLY WITHIN TRAINING SUBSET)
# =============================================================================
def compute_proj_baselines(y: np.ndarray, pidx: np.ndarray, n_projs: int) -> tuple[np.ndarray, float]:
    g_prior = float(np.mean(y))
    g_logit = logit_scalar(g_prior)
    p_logits = np.zeros(n_projs, dtype=np.float64)
    for p in range(n_projs):
        m = pidx == p
        # Laplace smooth with prior weight 10
        rate = (float(y[m].sum()) + 10.0 * g_prior) / (float(m.sum()) + 10.0)
        p_logits[p] = logit_scalar(rate)
    # Center so weighted mean project offset across rows is 0.0
    row_off = p_logits[pidx]
    row_off = row_off - float(row_off.mean())
    return row_off.astype(np.float32), g_logit


def build_oof_soft_targets(
    x_q10: np.ndarray,
    y: np.ndarray,
    pidx: np.ndarray,
    n_projs: int,
    seed: int,
    threads: int,
    alpha: float = 0.65,
) -> np.ndarray:
    t0 = time.time()
    n = len(y)
    strata = pidx * 2 + y.astype(np.int64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_p = np.zeros(n, dtype=np.float64)
    xf = x_q10.astype(np.float32)

    for fold, (tr_i, va_i) in enumerate(skf.split(xf, strata)):
        y_tr = y[tr_i]
        p_tr = pidx[tr_i]
        p_va = pidx[va_i]
        g_prior = float(y_tr.mean())
        g_logit = logit_scalar(g_prior)
        p_log_map = np.zeros(n_projs, dtype=np.float64)
        for p in range(n_projs):
            m = p_tr == p
            rate = (float(y_tr[m].sum()) + 10.0 * g_prior) / (float(m.sum()) + 10.0)
            p_log_map[p] = logit_scalar(rate) - g_logit
        base_tr = p_log_map[p_tr].astype(np.float32)
        base_va = p_log_map[p_va].astype(np.float32)

        cb = CatBoostClassifier(
            iterations=650,
            depth=6,
            learning_rate=0.045,
            l2_leaf_reg=12.0,
            subsample=0.80,
            rsm=0.70,
            random_seed=seed + fold * 17,
            thread_count=threads,
            verbose=0,
        )
        cb.fit(Pool(xf[tr_i], y_tr.astype(np.int32), baseline=base_tr))
        z_cb = cb.predict(Pool(xf[va_i], baseline=base_va), prediction_type="RawFormulaVal")

        lgbm = lgb.LGBMClassifier(
            n_estimators=450,
            num_leaves=47,
            min_child_samples=50,
            learning_rate=0.04,
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.70,
            reg_lambda=15.0,
            random_state=seed + 100 + fold * 17,
            n_jobs=threads,
            verbose=-1,
        )
        lgbm.fit(xf[tr_i], y_tr.astype(np.int32), init_score=base_tr.astype(np.float64))
        z_lgb = lgbm.predict(xf[va_i], raw_score=True) + base_va.astype(np.float64)

        # Standardized ridge logistic with project one-hot
        mu = xf[tr_i].mean(axis=0, keepdims=True)
        sd = np.maximum(xf[tr_i].std(axis=0, keepdims=True), 16.0)
        x_lr_tr = np.hstack([np.clip((xf[tr_i] - mu) / sd, -8.0, 8.0), np.eye(n_projs, dtype=np.float32)[p_tr]])
        x_lr_va = np.hstack([np.clip((xf[va_i] - mu) / sd, -8.0, 8.0), np.eye(n_projs, dtype=np.float32)[p_va]])
        lr_clf = LogisticRegression(C=0.25, max_iter=300, solver="lbfgs")
        lr_clf.fit(x_lr_tr, y_tr.astype(np.int32))
        z_lr = lr_clf.decision_function(x_lr_va)

        z_ens = 0.50 * z_cb + 0.35 * z_lgb + 0.15 * z_lr
        oof_p[va_i] = sigmoid_np(z_ens)

    oof_auc = fast_auc(oof_p, y)
    log(f"  5-fold OOF teacher ready in {time.time() - t0:.1f}s (pooled OOF AUC={oof_auc:.5f})")
    return (alpha * oof_p + (1.0 - alpha) * y).astype(np.float32)


# =============================================================================
# 2. STUDENT 1: 184 -> 32 ReLU^2 -> 1 MLP WITH STE INT8 QAT
# =============================================================================
def ste_round_clamp(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    xc = torch.clamp(x, lo, hi)
    xr = torch.round(xc)
    return (xr - xc).detach() + xc


class QuantAwareRelu2MLP(nn.Module):
    def __init__(self, in_dim: int = 184, hidden: int = 32, dropout: float = 0.08):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.out = nn.Linear(hidden, 1)
        self.drop = nn.Dropout(dropout)
        self.register_buffer("act_max", torch.tensor(4.0, dtype=torch.float32))

    def forward_float(self, x_f: torch.Tensor) -> torch.Tensor:
        z1 = F.relu(self.fc1(x_f))
        q_f = torch.clamp(z1 * (255.0 / self.act_max.clamp(min=0.25)), 0.0, 255.0)
        q2_f = (q_f * q_f) / 256.0
        q2_f = self.drop(q2_f)
        return self.out(q2_f).squeeze(-1)

    def forward_qat(self, x_q8_f: torch.Tensor) -> torch.Tensor:
        # Simulate exact Rust eval_mlp_prestd integer operations with STE gradients
        w1 = self.fc1.weight
        b1 = self.fc1.bias
        w1_max = w1.detach().abs().max().clamp(min=1e-6)
        s_w1 = 127.0 / w1_max
        w1_q = ste_round_clamp(w1 * s_w1, -127.0, 127.0)
        b1_q = ste_round_clamp(b1 * (s_w1 * 256.0), -2.0e9, 2.0e9)

        acc = F.linear(x_q8_f, w1_q, b1_q)
        relu = F.relu(acc)
        req_shift = 20
        next_scale = 255.0 / self.act_max.detach().clamp(min=0.25)
        req_mul = torch.clamp(torch.round((next_scale / (s_w1 * 256.0)) * (1 << req_shift)), min=1.0)
        q = ste_round_clamp((relu * req_mul + float(1 << (req_shift - 1))) / float(1 << req_shift), 0.0, 255.0)
        q2 = torch.floor((q * q) / 256.0)
        q2 = (q2 - (q * q) / 256.0).detach() + (q * q) / 256.0
        q2 = torch.clamp(q2, 0.0, 255.0)

        w2 = self.out.weight.squeeze(0)
        b2 = self.out.bias.squeeze(0)
        w2_max = w2.detach().abs().max().clamp(min=1e-6)
        s_w2 = 127.0 / w2_max
        w2_q = ste_round_clamp(w2 * s_w2, -127.0, 127.0)
        b2_q = ste_round_clamp(b2 * s_w2, -2.0e9, 2.0e9)
        raw = (q2 * w2_q[None, :]).sum(dim=1) + b2_q
        return raw / s_w2

    def export_int_spec(self, mu_q10: np.ndarray, inv_sd_q16: np.ndarray) -> dict:
        with torch.no_grad():
            w1 = self.fc1.weight.detach().cpu().numpy().astype(np.float64)
            b1 = self.fc1.bias.detach().cpu().numpy().astype(np.float64)
            w1_max = max(float(np.max(np.abs(w1))), 1e-6)
            s_w1 = 127.0 / w1_max
            w1_i8 = np.clip(np.rint(w1 * s_w1), -127, 127).astype(np.int8)
            b1_i32 = np.clip(np.rint(b1 * s_w1 * 256.0), -2147483648, 2147483647).astype(np.int32)

            req_shift = 20
            act_m = max(float(self.act_max.item()), 0.25)
            next_scale = 255.0 / act_m
            req_mul = max(1, int(round((next_scale / (s_w1 * 256.0)) * (1 << req_shift))))

            w2 = self.out.weight.detach().cpu().numpy().astype(np.float64).reshape(-1)
            b2 = float(self.out.bias.detach().cpu().numpy().reshape(-1)[0])
            w2_max = max(float(np.max(np.abs(w2))), 1e-6)
            s_w2 = 127.0 / w2_max
            out_w_i8 = np.clip(np.rint(w2 * s_w2), -127, 127).astype(np.int8)
            out_b_i32 = int(np.clip(round(b2 * s_w2), -2147483648, 2147483647))
            out_shift = 20
            out_mul = max(1, int(round((65536.0 / s_w2) * (1 << out_shift))))

        return {
            "in_dim": int(w1.shape[1]),
            "hidden": int(w1.shape[0]),
            "mu_q10": mu_q10.astype(np.int16),
            "inv_sd_q16": inv_sd_q16.astype(np.int32),
            "w1_i8": w1_i8,
            "b1_i32": b1_i32,
            "act_mode": ACT_RELU2,
            "req_mul": int(req_mul),
            "req_shift": int(req_shift),
            "out_w_i8": out_w_i8,
            "out_b_i32": int(out_b_i32),
            "out_mul": int(out_mul),
            "out_shift": int(out_shift),
        }


def train_mlp_qat(
    x_q10_tr: np.ndarray,
    y_soft_tr: np.ndarray,
    pidx_tr: np.ndarray,
    n_projs: int,
    seed: int,
    threads: int,
    float_epochs: int = 22,
    qat_epochs: int = 8,
    bs: int = 512,
) -> dict:
    t0 = time.time()
    torch.set_num_threads(max(1, min(threads, 8)))
    torch.manual_seed(seed)
    np.random.seed(seed)

    mu_q10, inv_sd_q16 = fit_standardizer_q10_to_q8(x_q10_tr)
    x_q8 = standardize_q10_to_q8_np(x_q10_tr, mu_q10, inv_sd_q16)

    x_q8_t = torch.from_numpy(x_q8.astype(np.float32))
    x_f_t = x_q8_t / 256.0
    y_t = torch.from_numpy(y_soft_tr.astype(np.float32))
    p_t = torch.from_numpy(pidx_tr.astype(np.int64))

    model = QuantAwareRelu2MLP(in_dim=x_q10_tr.shape[1], hidden=32, dropout=0.08)
    # Initialize act_max & output bias near prior log-odds
    with torch.no_grad():
        z_init = F.relu(model.fc1(x_f_t[: min(8192, len(x_f_t))]))
        q999 = float(torch.quantile(z_init.reshape(-1), 0.999).item())
        model.act_max.fill_(max(q999 * 1.25, 1.5))
        model.out.bias.fill_(logit_scalar(float(y_soft_tr.mean())))

    b_proj = nn.Parameter(torch.zeros(n_projs, dtype=torch.float32))
    opt = torch.optim.AdamW(list(model.parameters()) + [b_proj], lr=2.5e-3, weight_decay=1.5e-2)
    total_epochs = float_epochs + qat_epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_epochs, eta_min=1e-4)

    n = len(x_q10_tr)
    gen = torch.Generator()
    gen.manual_seed(seed)

    for ep in range(total_epochs):
        is_qat = ep >= float_epochs
        if ep == float_epochs:
            # Lock activation dynamic range from 99.95% quantile before QAT fine-tuning
            model.eval()
            with torch.no_grad():
                z_cal = F.relu(model.fc1(x_f_t[: min(24576, n)]))
                q_hi = float(torch.quantile(z_cal.reshape(-1), 0.9995).item())
                model.act_max.fill_(max(q_hi * 1.08, 0.5))
            model.drop.p = 0.0  # deterministic activation distribution during QAT

        model.train()
        perm = torch.randperm(n, generator=gen)
        for st in range(0, n, bs):
            idx = perm[st : st + bs]
            b_centered = b_proj - b_proj.mean()
            if is_qat:
                logits = model.forward_qat(x_q8_t[idx]) + b_centered[p_t[idx]]
            else:
                logits = model.forward_float(x_f_t[idx]) + b_centered[p_t[idx]]
            loss = F.binary_cross_entropy_with_logits(logits, y_t[idx]) + 1e-3 * (b_centered * b_centered).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    spec = model.export_int_spec(mu_q10, inv_sd_q16)
    with torch.no_grad():
        qat_f = model.forward_qat(x_q8_t[:4096]).numpy().astype(np.float64)
    _, int_q16 = eval_mlp_prestd_np(x_q8[:4096], spec)
    corr = float(np.corrcoef(qat_f, int_q16.astype(np.float64) / 65536.0)[0, 1])
    log(f"  MLP (184->32 ReLU^2->1 QAT) trained in {time.time() - t0:.1f}s (QAT-to-int8 corr={corr:.6f})")
    assert corr > 0.999, f"Low MLP QAT correlation: {corr}"
    return spec


# =============================================================================
# 3. STUDENT 2: CATBOOST SYMMETRICTREE (512 x DEPTH 6) -> INT8 ODT FOREST
# =============================================================================
def train_catboost_odt(
    x_q10_tr: np.ndarray,
    y_soft_tr: np.ndarray,
    pidx_tr: np.ndarray,
    n_projs: int,
    seed: int,
    threads: int,
    n_trees: int = 512,
    depth: int = 6,
) -> dict:
    t0 = time.time()
    base_off, _ = compute_proj_baselines(y_soft_tr, pidx_tr, n_projs)
    xf = x_q10_tr.astype(np.float32)

    cb = CatBoostClassifier(
        iterations=n_trees,
        depth=depth,
        grow_policy="SymmetricTree",
        loss_function="CrossEntropy",
        learning_rate=0.045,
        l2_leaf_reg=16.0,
        border_count=254,
        subsample=0.80,
        rsm=0.65,
        random_seed=seed,
        thread_count=threads,
        verbose=0,
    )
    cb.fit(Pool(xf, y_soft_tr, baseline=base_off))

    # Float raw predictions WITHOUT project baseline (pure structural log-odds + global bias)
    raw_cb = cb.predict(xf, prediction_type="RawFormulaVal").astype(np.float64)

    with tempfile.NamedTemporaryFile(suffix=".json") as tf:
        cb.save_model(tf.name, format="json")
        m = json.loads(Path(tf.name).read_text(encoding="utf-8"))

    scale, bias = m.get("scale_and_bias", [1.0, [0.0]])
    scale_f = float(scale)
    bias_f = float(bias[0] if isinstance(bias, list) else bias)
    trees_json = m["oblivious_trees"]
    assert len(trees_json) == n_trees, f"Expected {n_trees} trees, got {len(trees_json)}"

    # Center each tree's 64 leaves around its midpoint to double int8 dynamic range precision!
    parsed_trees = []
    base_acc = bias_f
    max_abs_leaf = 1e-6
    for tr in trees_json:
        splits_rev = list(reversed(tr["splits"]))
        # Pad trivial splits if CatBoost emitted a shallower tree (rare with depth=6 on 80K rows)
        while len(splits_rev) < depth:
            splits_rev.insert(0, {"float_feature_index": 0, "border": 32767.0})
        fcols = [int(sp["float_feature_index"]) for sp in splits_rev]
        thrs = [int(np.clip(math.floor(float(sp["border"])), -32768, 32767)) for sp in splits_rev]
        lv_raw = np.asarray(tr["leaf_values"], dtype=np.float64) * scale_f
        while len(lv_raw) < (1 << depth):
            lv_raw = np.concatenate([lv_raw, lv_raw])
        mid = 0.5 * (float(lv_raw.max()) + float(lv_raw.min()))
        lv_centered = lv_raw - mid
        base_acc += mid
        max_abs_leaf = max(max_abs_leaf, float(np.max(np.abs(lv_centered))))
        parsed_trees.append((fcols, thrs, lv_centered))

    # Choose optimal global int8 quantum `scale_mul / (65536 * 2^scale_shift)` minimizing MSE
    scale_shift = 8
    sub_x = x_q10_tr[: min(16384, len(x_q10_tr))]
    sub_ref = raw_cb[: len(sub_x)]
    best_err = float("inf")
    best_spec = None

    for frac in (0.78, 0.84, 0.90, 0.95, 1.00):
        q_step = (max_abs_leaf * frac) / 127.0
        scale_mul = max(1, int(round(q_step * 65536.0 * (1 << scale_shift))))
        q_exact = scale_mul / (65536.0 * (1 << scale_shift))
        q_trees = []
        for fcols, thrs, lvc in parsed_trees:
            lv_i8 = np.clip(np.rint(lvc / q_exact), -127, 127).astype(np.int8)
            q_trees.append((fcols, thrs, lv_i8))
        cand_spec = {
            "depth": depth,
            "scale_shift": scale_shift,
            "scale_mul": scale_mul,
            "base_q16": int(round(base_acc * 65536.0)),
            "trees": q_trees,
        }
        _, q16_sub = eval_odt_forest_np(sub_x, cand_spec)
        pred_f = q16_sub.astype(np.float64) / 65536.0
        # Absorb tiny mean quantization drift into base_q16
        drift = float(np.mean(sub_ref - pred_f))
        cand_spec["base_q16"] += int(round(drift * 65536.0))
        _, q16_sub2 = eval_odt_forest_np(sub_x, cand_spec)
        err = float(np.mean((sub_ref - q16_sub2.astype(np.float64) / 65536.0) ** 2))
        if err < best_err:
            best_err = err
            best_spec = cand_spec

    assert best_spec is not None
    _, full_q16 = eval_odt_forest_np(sub_x, best_spec)
    corr = float(np.corrcoef(sub_ref, full_q16.astype(np.float64) / 65536.0)[0, 1])
    rmse = math.sqrt(best_err)
    log(
        f"  CatBoost SymmetricTree ({n_trees}x{depth} -> i8 leaves) trained in {time.time() - t0:.1f}s "
        f"(float-to-int8 corr={corr:.6f}, logit_rmse={rmse:.5f})"
    )
    assert corr > 0.9995, f"Low ODT int8 correlation: {corr}"
    return best_spec


# =============================================================================
# 4. TEMPORAL-10% HOLDOUT LOGISTIC FUSION & MONOTONE ISOTONIC LUTS
# =============================================================================
def fit_holdout_fusion_and_calib(
    mlp_q16_hold: np.ndarray,
    odt_q16_hold: np.ndarray,
    y_hold: np.ndarray,
    pidx_hold: np.ndarray,
    n_projs: int,
    target_prior: float,
) -> dict:
    mf = mlp_q16_hold.astype(np.float64) / 65536.0
    of = odt_q16_hold.astype(np.float64) / 65536.0
    mu_m, sd_m = float(mf.mean()), max(float(mf.std()), 1e-4)
    mu_o, sd_o = float(of.mean()), max(float(of.std()), 1e-4)
    zm = (mf - mu_m) / sd_m
    zo = (of - mu_o) / sd_o
    yb = y_hold.astype(np.float64)

    # Saerens-Latinne-Decaestecker importance weights correcting hold10's pre-2019-07 SZZ
    # right-censoring back to DEV9*'s uncensored training base rate (strictly DEV9*-internal!).
    pi_hold = min(max(float(yb.mean()), 1e-4), 1.0 - 1e-4)
    pi_tar = min(max(float(target_prior), 1e-4), 1.0 - 1e-4)
    sw = np.where(yb >= 0.5, pi_tar / pi_hold, (1.0 - pi_tar) / (1.0 - pi_hold))
    sw = sw / float(sw.mean())

    # Fit non-negative convex blend ratio (alpha_m, alpha_o) maximizing within-project BCE on hold_10
    def blend_obj(params):
        wm = math.exp(float(params[0]))
        wo = math.exp(float(params[1]))
        b = params[2:]
        z = np.clip(wm * zm + wo * zo + b[pidx_hold], -25.0, 25.0)
        p = 1.0 / (1.0 + np.exp(-z))
        bce = -float(np.mean(yb * np.log(p + 1e-9) + (1.0 - yb) * np.log(1.0 - p + 1e-9)))
        return bce + 1e-3 * float(np.sum(b * b))

    init_p = np.zeros(2 + n_projs, dtype=np.float64)
    res_b = minimize(blend_obj, init_p, method="L-BFGS-B")
    wm_raw = math.exp(float(res_b.x[0]))
    wo_raw = math.exp(float(res_b.x[1]))
    alpha_m = wm_raw / (wm_raw + wo_raw)
    alpha_o = wo_raw / (wm_raw + wo_raw)

    # Fit 1D global Platt scaling (0.7*Brier + 0.3*BCE) weighted to DEV9* uncensored prior
    def fit_1d_scale(z_std: np.ndarray) -> tuple[float, float]:
        s_sd = max(float(z_std.std()), 1e-4)
        zn = z_std / s_sd

        def platt_obj(ab):
            a, b = float(ab[0]), float(ab[1])
            z = np.clip(a * zn + b, -25.0, 25.0)
            p = 1.0 / (1.0 + np.exp(-z))
            brier = float(np.mean(sw * ((p - yb) ** 2)))
            bce = -float(np.mean(sw * (yb * np.log(p + 1e-9) + (1.0 - yb) * np.log(1.0 - p + 1e-9))))
            return 0.7 * brier + 0.3 * bce + 1e-4 * (a * a + b * b)

        r = minimize(platt_obj, [1.0, logit_scalar(pi_tar)], method="BFGS")
        a = max(float(r.x[0]), 0.1)
        b = float(r.x[1])
        return a / s_sd, b

    z_small_raw = alpha_m * zm + alpha_o * zo
    scale_s, bias_s = fit_1d_scale(z_small_raw)
    scale_n, bias_n = fit_1d_scale(zm)

    return {
        "alpha_m": alpha_m,
        "alpha_o": alpha_o,
        "scale_s": scale_s,
        "bias_s": bias_s,
        "scale_n": scale_n,
        "bias_n": bias_n,
        "hold_mu_m": mu_m,
        "hold_sd_m": sd_m,
        "hold_mu_o": mu_o,
        "hold_sd_o": sd_o,
    }


def make_fusion_q16(
    mlp_q16_ref: np.ndarray,
    odt_q16_ref: np.ndarray | None,
    cal_params: dict,
    is_nano: bool,
) -> dict:
    mf = mlp_q16_ref.astype(np.float64) / 65536.0
    mu_m, sd_m = float(mf.mean()), max(float(mf.std()), 1e-4)
    mlp_mu_q16 = int(round(mu_m * 65536.0))

    if is_nano:
        w_m = cal_params["scale_n"] / sd_m
        return {
            "bias_q16": int(round(cal_params["bias_n"] * 65536.0)),
            "mlp_mu_q16": mlp_mu_q16,
            "mlp_w_q16": max(1, int(round(w_m * 65536.0))),
            "odt_mu_q16": 0,
            "odt_w_q16": 0,
            "voc_mu_q16": 0,
            "voc_w_q16": 0,
        }

    assert odt_q16_ref is not None
    of = odt_q16_ref.astype(np.float64) / 65536.0
    mu_o, sd_o = float(of.mean()), max(float(of.std()), 1e-4)
    odt_mu_q16 = int(round(mu_o * 65536.0))
    w_m = (cal_params["scale_s"] * cal_params["alpha_m"]) / sd_m
    w_o = (cal_params["scale_s"] * cal_params["alpha_o"]) / sd_o
    return {
        "bias_q16": int(round(cal_params["bias_s"] * 65536.0)),
        "mlp_mu_q16": mlp_mu_q16,
        "mlp_w_q16": max(1, int(round(w_m * 65536.0))),
        "odt_mu_q16": odt_mu_q16,
        "odt_w_q16": max(1, int(round(w_o * 65536.0))),
        "voc_mu_q16": 0,
        "voc_w_q16": 0,
    }


def build_monotone_isotonic_lut256(
    total_q16_hold: np.ndarray,
    y_hold: np.ndarray,
    target_prior: float,
) -> dict:
    """
    Fits a 256-entry strictly non-decreasing PAVA isotonic LUT on `total_q16_hold`
    with `span_q16` an exact multiple of 255 (uniform integer knot spacing!),
    reweighted to DEV9*'s uncensored base rate to remove holdout-tail right-censoring bias.
    """
    s = total_q16_hold.astype(np.float64)
    y = y_hold.astype(np.float64)
    pi_hold = min(max(float(y.mean()), 1e-4), 1.0 - 1e-4)
    pi_tar = min(max(float(target_prior), 1e-4), 1.0 - 1e-4)
    sw = np.where(y >= 0.5, pi_tar / pi_hold, (1.0 - pi_tar) / (1.0 - pi_hold))
    sw = sw / float(sw.mean())

    lo_raw = float(np.quantile(s, 0.002))
    hi_raw = float(np.quantile(s, 0.998))
    if hi_raw <= lo_raw + 255.0:
        hi_raw = lo_raw + 255.0 * 64.0

    # Force span_q16 % 255 == 0 so knot_q16(idx) = lo_q16 + idx * step has 0-LSB rounding drift!
    step_q16 = max(1, int(math.ceil((hi_raw - lo_raw) / 255.0)))
    span_q16 = step_q16 * 255
    lo_q16 = int(round(0.5 * (lo_raw + hi_raw - span_q16)))

    idx = np.clip(((total_q16_hold.astype(np.int64) - lo_q16) * 255) // span_q16, 0, 255)
    cnt = np.bincount(idx, weights=sw, minlength=256).astype(np.float64)
    pos = np.bincount(idx, weights=sw * y, minlength=256).astype(np.float64)

    # Smooth toward logistic sigmoid(knot_q16 / 65536) prior (2.0 pseudo-counts) so sparse bins stay smooth!
    knots_f = (lo_q16 + np.arange(256, dtype=np.float64) * step_q16) / 65536.0
    prior_curve = sigmoid_np(knots_f)
    cnt_s = cnt + 2.0
    pos_s = pos + 2.0 * prior_curve

    # Pool Adjacent Violators Algorithm (PAVA)
    blocks: list[list] = []
    for b in range(256):
        blocks.append([pos_s[b] / cnt_s[b], cnt_s[b], b, b])
        while len(blocks) >= 2 and blocks[-2][0] > blocks[-1][0]:
            v2, w2, s2, e2 = blocks.pop()
            v1, w1, s1, e1 = blocks.pop()
            w = w1 + w2
            blocks.append([(v1 * w1 + v2 * w2) / w, w, s1, e2])

    lut_f = np.zeros(256, dtype=np.float64)
    for v, _, s1, e2 in blocks:
        lut_f[s1 : e2 + 1] = np.clip(v, 0.001, 0.999)
    lut_u16 = np.clip(np.rint(lut_f * 65535.0), 0, 65535).astype(np.uint16)
    # Enforce strict non-decreasing monotonicity in u16
    lut_u16 = np.maximum.accumulate(lut_u16)
    return {
        "lo_q16": int(lo_q16),
        "span_q16": int(span_q16),
        "lut_u16": lut_u16,
    }


# =============================================================================
# 5. EXACT VALENCE1 BINARY WRITER & 0-LSB RUST ROUND-TRIP VERIFIER
# =============================================================================
def encode_valence1(
    featureset: str,
    n_features: int,
    fusion: dict,
    calib: dict,
    mlp_spec: dict | None,
    odt_spec: dict | None,
) -> bytes:
    flags = 0
    if mlp_spec is not None:
        flags |= FLAG_HAS_MLP
    if odt_spec is not None:
        flags |= FLAG_HAS_ODT
    if featureset == "v11":
        flags |= FLAG_FEATSET_V11

    out = bytearray()
    out.extend(VALENCE1_MAGIC)
    out.extend(struct.pack("<IIHH", VALENCE1_VERSION, flags, n_features, 0))
    out.extend(
        struct.pack(
            "<iiiiiii",
            int(fusion["bias_q16"]),
            int(fusion["mlp_mu_q16"]),
            int(fusion["mlp_w_q16"]),
            int(fusion["odt_mu_q16"]),
            int(fusion["odt_w_q16"]),
            int(fusion["voc_mu_q16"]),
            int(fusion["voc_w_q16"]),
        )
    )
    out.extend(struct.pack("<ii", int(calib["lo_q16"]), int(calib["span_q16"])))
    lut = np.asarray(calib["lut_u16"], dtype="<u2")
    assert lut.shape == (256,)
    out.extend(lut.tobytes())

    if mlp_spec is not None:
        in_dim = int(mlp_spec["in_dim"])
        hid = int(mlp_spec["hidden"])
        out.extend(
            struct.pack(
                "<HBBii",
                in_dim,
                1,  # n_layers = 1
                int(mlp_spec["out_shift"]),
                int(mlp_spec["out_mul"]),
                int(mlp_spec["out_b_i32"]),
            )
        )
        out.extend(np.asarray(mlp_spec["mu_q10"], dtype="<i2").tobytes())
        out.extend(np.asarray(mlp_spec["inv_sd_q16"], dtype="<i4").tobytes())
        # Layer 0
        out.extend(
            struct.pack(
                "<HHBBi",
                in_dim,
                hid,
                int(mlp_spec["act_mode"]),
                int(mlp_spec["req_shift"]),
                int(mlp_spec["req_mul"]),
            )
        )
        w1 = np.asarray(mlp_spec["w1_i8"], dtype=np.int8)
        assert w1.shape == (hid, in_dim)
        out.extend(w1.tobytes())
        out.extend(np.asarray(mlp_spec["b1_i32"], dtype="<i4").tobytes())
        out.extend(np.asarray(mlp_spec["out_w_i8"], dtype=np.int8).tobytes())

    if odt_spec is not None:
        trees = odt_spec["trees"]
        depth = int(odt_spec["depth"])
        out.extend(
            struct.pack(
                "<HBBii",
                len(trees),
                depth,
                int(odt_spec["scale_shift"]),
                int(odt_spec["base_q16"]),
                int(odt_spec["scale_mul"]),
            )
        )
        for fcols, thrs, leaves in trees:
            out.extend(np.asarray(fcols, dtype="<u2").tobytes())
            out.extend(np.asarray(thrs, dtype="<i2").tobytes())
            out.extend(np.asarray(leaves, dtype=np.int8).tobytes())

    return bytes(out)


def verify_rust_parity_0lsb(
    valence_bin: Path,
    model_path: Path,
    x_sample_q10: np.ndarray,
    fusion: dict,
    calib: dict,
    mlp_spec: dict,
    odt_spec: dict | None,
    expected_bytes: int,
    expected_fs: str,
) -> dict:
    actual_bytes = model_path.stat().st_size
    assert actual_bytes == expected_bytes, f"{model_path}: expected {expected_bytes} B, got {actual_bytes} B"

    insp = subprocess.run(
        [str(valence_bin), "inspect", str(model_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    insp_txt = insp.stdout.strip()
    assert f"bytes={expected_bytes}" in insp_txt, f"inspect mismatch: {insp_txt}"
    assert f"featureset={expected_fs}" in insp_txt, f"featureset mismatch: {insp_txt}"

    x_q8 = standardize_q10_to_q8_np(x_sample_q10, mlp_spec["mu_q10"], mlp_spec["inv_sd_q16"])
    mlp_raw, mlp_q16 = eval_mlp_prestd_np(x_q8, mlp_spec)
    if odt_spec is not None:
        odt_raw, odt_q16 = eval_odt_forest_np(x_sample_q10, odt_spec)
    else:
        odt_raw = np.zeros(len(x_sample_q10), dtype=np.int32)
        odt_q16 = np.zeros(len(x_sample_q10), dtype=np.int32)
    tot_q16 = fuse_q16_np(mlp_q16, odt_q16, fusion)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        x_file = td_p / "sample.i16"
        x_sample_q10.astype("<i2").tofile(x_file)

        for mode in ("step", "interp"):
            prob_u16 = (
                calib_lookup_step_np(tot_q16, calib)
                if mode == "step"
                else calib_lookup_interp_np(tot_q16, calib)
            )
            buggy_u8 = (prob_u16 >= 32768).astype(np.uint8)
            pad_u8 = np.zeros(len(x_sample_q10), dtype=np.uint8)

            dt = np.dtype(
                [
                    ("mlp_raw", "<i4"),
                    ("mlp_q16", "<i4"),
                    ("odt_raw", "<i4"),
                    ("odt_q16", "<i4"),
                    ("tot_q16", "<i4"),
                    ("prob_u16", "<u2"),
                    ("buggy", "u1"),
                    ("pad", "u1"),
                ]
            )
            py_recs = np.empty(len(x_sample_q10), dtype=dt)
            py_recs["mlp_raw"] = mlp_raw
            py_recs["mlp_q16"] = mlp_q16
            py_recs["odt_raw"] = odt_raw
            py_recs["odt_q16"] = odt_q16
            py_recs["tot_q16"] = tot_q16
            py_recs["prob_u16"] = prob_u16
            py_recs["buggy"] = buggy_u8
            py_recs["pad"] = pad_u8
            py_bytes = py_recs.tobytes()

            rust_out = td_p / f"rust_{mode}.bin"
            subprocess.run(
                [
                    str(valence_bin),
                    "score-batch-i16",
                    str(model_path),
                    str(x_file),
                    str(len(x_sample_q10)),
                    "--calib",
                    mode,
                    "--out",
                    str(rust_out),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            rust_bytes = rust_out.read_bytes()
            if py_bytes != rust_bytes:
                r_recs = np.frombuffer(rust_bytes, dtype=dt)
                for field in dt.names:
                    diff = np.max(np.abs(py_recs[field].astype(np.int64) - r_recs[field].astype(np.int64)))
                    if diff > 0:
                        raise AssertionError(f"Parity mismatch in {model_path.name} ({mode}) field {field}: max_diff={diff}")
                raise AssertionError(f"Raw byte mismatch in {model_path.name} ({mode})")

    sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    log(f"  VERIFIED 0-LSB Rust parity (step + interp) for {model_path.name} ({actual_bytes} B, sha256={sha[:16]}...)")
    return {"bytes": actual_bytes, "sha256": sha, "inspect": insp_txt, "zero_lsb_parity_step_and_interp": True}


# =============================================================================
# MAIN CONTROLLED TRAINER ENTRYPOINT
# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--featureset", choices=["v10", "v11"], required=True)
    ap.add_argument("--x-q10", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--valence-bin", required=True)
    ap.add_argument("--out-small", required=True)
    ap.add_argument("--out-nano", required=True)
    ap.add_argument("--out-summary", required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 8))
    args = ap.parse_args()

    t_start = time.time()
    with Path(args.meta).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    n_all = len(rows)
    x_all = np.fromfile(args.x_q10, dtype="<i2").reshape(n_all, 184)

    # Rule 0a DEV9* label-hole hygiene: drop (group, top_dir) with >= 200 train commits and 0 positives
    tr_cnt: dict[tuple[str, str], int] = defaultdict(int)
    tr_pos: dict[tuple[str, str], int] = defaultdict(int)
    for r in rows:
        if r["part"] == "train" and r["top_dir"]:
            k = (r["group"], r["top_dir"])
            tr_cnt[k] += 1
            tr_pos[k] += int(r["buggy"])
    holes = {k for k, c in tr_cnt.items() if c >= 200 and tr_pos[k] == 0}
    keep_mask = np.array([(r["group"], r["top_dir"]) not in holes for r in rows], dtype=bool)

    kept_rows = [rows[i] for i in np.flatnonzero(keep_mask)]
    x_dev = x_all[keep_mask]
    y_dev = np.array([int(r["buggy"]) for r in kept_rows], dtype=np.float64)
    pnames = sorted({r["group"] for r in kept_rows})
    pmap = {p: i for i, p in enumerate(pnames)}
    pidx_dev = np.array([pmap[r["group"]] for r in kept_rows], dtype=np.int64)
    ts_dev = np.array([int(r["author_date"]) for r in kept_rows], dtype=np.int64)
    n_dev = len(kept_rows)

    # Chronological per-project 90% train / last 10% temporal holdout split
    tr90_mask = np.zeros(n_dev, dtype=bool)
    hold10_mask = np.zeros(n_dev, dtype=bool)
    for p_id in range(len(pnames)):
        p_idxs = np.flatnonzero(pidx_dev == p_id)
        # Rows are already sorted by (author_date, commit_id), enforce stable chronological order
        ord_p = p_idxs[np.argsort(ts_dev[p_idxs], kind="mergesort")]
        cut = int(len(ord_p) * 0.90)
        tr90_mask[ord_p[:cut]] = True
        hold10_mask[ord_p[cut:]] = True

    log(
        f"=== VALENCE TRAINER ({args.featureset.upper()}) | DEV9={n_all} -> DEV9*={n_dev} "
        f"(buggy={y_dev.mean():.6f}, tr90={int(tr90_mask.sum())}, hold10={int(hold10_mask.sum())}) ==="
    )

    # -------------------------------------------------------------------------
    # STAGE A: Temporal-90% Fit -> Leak-Free Temporal-10% Holdout Fusion & LUTs
    # -------------------------------------------------------------------------
    log("--- Stage A: Fitting temporal-90% models for leak-free temporal-10% fusion & calibration ---")
    x_tr90, y_tr90, p_tr90 = x_dev[tr90_mask], y_dev[tr90_mask], pidx_dev[tr90_mask]
    x_h10, y_h10, p_h10 = x_dev[hold10_mask], y_dev[hold10_mask], pidx_dev[hold10_mask]

    y_soft_90 = build_oof_soft_targets(x_tr90, y_tr90, p_tr90, len(pnames), args.seed, args.threads)
    mlp_90 = train_mlp_qat(x_tr90, y_soft_90, p_tr90, len(pnames), args.seed, args.threads)
    odt_90 = train_catboost_odt(x_tr90, y_soft_90, p_tr90, len(pnames), args.seed, args.threads)

    x_h10_q8 = standardize_q10_to_q8_np(x_h10, mlp_90["mu_q10"], mlp_90["inv_sd_q16"])
    _, mlp_q16_h10 = eval_mlp_prestd_np(x_h10_q8, mlp_90)
    _, odt_q16_h10 = eval_odt_forest_np(x_h10, odt_90)

    dev_prior = float(y_dev.mean())
    cal_params = fit_holdout_fusion_and_calib(mlp_q16_h10, odt_q16_h10, y_h10, p_h10, len(pnames), dev_prior)
    fusion_small_90 = make_fusion_q16(mlp_q16_h10, odt_q16_h10, cal_params, is_nano=False)
    fusion_nano_90 = make_fusion_q16(mlp_q16_h10, None, cal_params, is_nano=True)

    tot_small_h10 = fuse_q16_np(mlp_q16_h10, odt_q16_h10, fusion_small_90)
    tot_nano_h10 = fuse_q16_np(mlp_q16_h10, np.zeros_like(mlp_q16_h10), fusion_nano_90)

    # Fit SEPARATE Small and Nano monotone 256-entry isotonic LUTs on temporal-10% holdout!
    calib_small = build_monotone_isotonic_lut256(tot_small_h10, y_h10, dev_prior)
    calib_nano = build_monotone_isotonic_lut256(tot_nano_h10, y_h10, dev_prior)

    sm_h10_macro, sm_h10_pp = macro_auc(tot_small_h10.astype(np.float64), y_h10, p_h10, pnames)
    na_h10_macro, na_h10_pp = macro_auc(tot_nano_h10.astype(np.float64), y_h10, p_h10, pnames)
    sm_h10_step = prob_metrics(calib_lookup_step_np(tot_small_h10, calib_small).astype(np.float64) / 65535.0, y_h10)
    sm_h10_interp = prob_metrics(calib_lookup_interp_np(tot_small_h10, calib_small).astype(np.float64) / 65535.0, y_h10)
    na_h10_step = prob_metrics(calib_lookup_step_np(tot_nano_h10, calib_nano).astype(np.float64) / 65535.0, y_h10)
    na_h10_interp = prob_metrics(calib_lookup_interp_np(tot_nano_h10, calib_nano).astype(np.float64) / 65535.0, y_h10)

    log(
        f"  Holdout-10% Small: MacroAUC={sm_h10_macro:.5f} (w_mlp={cal_params['alpha_m']:.3f}, w_odt={cal_params['alpha_o']:.3f}) "
        f"DS_step={sm_h10_step['ds']:.2f} DS_interp={sm_h10_interp['ds']:.2f}"
    )
    log(
        f"  Holdout-10% Nano:  MacroAUC={na_h10_macro:.5f} "
        f"DS_step={na_h10_step['ds']:.2f} DS_interp={na_h10_interp['ds']:.2f}"
    )

    # -------------------------------------------------------------------------
    # STAGE B: Full 100% DEV9* Refit (Aligned to Frozen Holdout-10% Fusion/LUTs)
    # -------------------------------------------------------------------------
    log("--- Stage B: Refitting final MLP + CatBoost SymmetricTree on 100% DEV9* ---")
    y_soft_100 = build_oof_soft_targets(x_dev, y_dev, pidx_dev, len(pnames), args.seed + 1000, args.threads)
    mlp_100 = train_mlp_qat(x_dev, y_soft_100, pidx_dev, len(pnames), args.seed + 1000, args.threads)
    odt_100 = train_catboost_odt(x_dev, y_soft_100, pidx_dev, len(pnames), args.seed + 1000, args.threads)

    x_dev_q8 = standardize_q10_to_q8_np(x_dev, mlp_100["mu_q10"], mlp_100["inv_sd_q16"])
    _, mlp_q16_100 = eval_mlp_prestd_np(x_dev_q8, mlp_100)
    _, odt_q16_100 = eval_odt_forest_np(x_dev, odt_100)

    # Align 100% DEV9* logits using the holdout-10% slice's mean/std so the frozen holdout-10%
    # isotonic LUTs map identically without refitting calibration on in-sample data!
    fusion_small_100 = make_fusion_q16(mlp_q16_100[hold10_mask], odt_q16_100[hold10_mask], cal_params, is_nano=False)
    fusion_nano_100 = make_fusion_q16(mlp_q16_100[hold10_mask], None, cal_params, is_nano=True)

    # -------------------------------------------------------------------------
    # WRITE VALENCE1 BINARIES & VERIFY 0-LSB PARITY AGAINST RUST CLI
    # -------------------------------------------------------------------------
    out_small_p = Path(args.out_small)
    out_nano_p = Path(args.out_nano)
    out_small_p.parent.mkdir(parents=True, exist_ok=True)
    out_nano_p.parent.mkdir(parents=True, exist_ok=True)

    small_bytes = encode_valence1(args.featureset, 184, fusion_small_100, calib_small, mlp_100, odt_100)
    nano_bytes = encode_valence1(args.featureset, 184, fusion_nano_100, calib_nano, mlp_100, None)
    out_small_p.write_bytes(small_bytes)
    out_nano_p.write_bytes(nano_bytes)

    rng = np.random.default_rng(args.seed)
    sample_idx = rng.choice(n_dev, size=min(2048, n_dev), replace=False)
    x_sample = x_dev[sample_idx]
    vbin = Path(args.valence_bin)

    ver_small = verify_rust_parity_0lsb(
        vbin, out_small_p, x_sample, fusion_small_100, calib_small, mlp_100, odt_100, 52810, args.featureset
    )
    ver_nano = verify_rust_parity_0lsb(
        vbin, out_nano_p, x_sample, fusion_nano_100, calib_nano, mlp_100, None, 7742, args.featureset
    )

    summary = {
        "featureset": args.featureset,
        "seed": args.seed,
        "n_dev9_all": n_all,
        "n_dev9_star": n_dev,
        "dropped_label_holes": [list(h) for h in sorted(holes)],
        "dev9_star_buggy_rate": round(float(y_dev.mean()), 6),
        "n_train_90pct": int(tr90_mask.sum()),
        "n_holdout_10pct": int(hold10_mask.sum()),
        "fusion_blend": {
            "alpha_mlp": round(cal_params["alpha_m"], 6),
            "alpha_odt": round(cal_params["alpha_o"], 6),
            "small_fusion_q16": fusion_small_100,
            "nano_fusion_q16": fusion_nano_100,
        },
        "calib_small": {
            "lo_q16": calib_small["lo_q16"],
            "span_q16": calib_small["span_q16"],
            "span_mod_255": calib_small["span_q16"] % 255,
            "lut_min": int(calib_small["lut_u16"][0]),
            "lut_max": int(calib_small["lut_u16"][255]),
        },
        "calib_nano": {
            "lo_q16": calib_nano["lo_q16"],
            "span_q16": calib_nano["span_q16"],
            "span_mod_255": calib_nano["span_q16"] % 255,
            "lut_min": int(calib_nano["lut_u16"][0]),
            "lut_max": int(calib_nano["lut_u16"][255]),
        },
        "holdout_10pct_eval": {
            "small": {
                "macro_auc": sm_h10_macro,
                "pooled_auc": round(fast_auc(tot_small_h10.astype(np.float64), y_h10), 6),
                "per_proj_auc": sm_h10_pp,
                "step": sm_h10_step,
                "interp": sm_h10_interp,
            },
            "nano": {
                "macro_auc": na_h10_macro,
                "pooled_auc": round(fast_auc(tot_nano_h10.astype(np.float64), y_h10), 6),
                "per_proj_auc": na_h10_pp,
                "step": na_h10_step,
                "interp": na_h10_interp,
            },
        },
        "artifacts": {
            "small": ver_small,
            "nano": ver_nano,
        },
        "wall_sec": round(time.time() - t_start, 2),
    }
    out_sum_p = Path(args.out_summary)
    out_sum_p.parent.mkdir(parents=True, exist_ok=True)
    out_sum_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    log(f"=== COMPLETE ({args.featureset.upper()}) in {summary['wall_sec']:.1f}s -> {out_sum_p} ===")


if __name__ == "__main__":
    main()
