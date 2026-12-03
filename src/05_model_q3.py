"""6단계: Q3 한계기업 진입 예측 모델.

실행: python src/05_model_q3.py
입력: data/processed/panel.csv
출력: results/q3_*.csv, results/q3_summary.txt, figures/fig7~9

두 가지 예측 문제를 푼다.
  A. 다음 해 신규 진입 (중간 보고서의 타깃)
     대상: t년에 한계기업이 아닌 기업-연도 / 정답: t+1년 한계기업 여부
     학습 t=2017~2021 (정답 연도 2018~2022) / 검증 t=2022~2024 (정답 연도 2023~2025)
  B. 3년 뒤 진입 조기경보 (최종 보고서에서 추가)
     대상: t년에 ICR≥1(또는 무차입)인 기업-연도 / 정답: t+3년 한계기업 여부
     ※ t년에 ICR≥1이면 t+1, t+2년에는 정의상 한계기업이 될 수 없어서 '3년 안에'와 'T+3년에'가 같다
     학습 t=2015~2019 (정답 연도 2018~2022) / 검증 t=2020~2022 (정답 연도 2023~2025)
각 문제마다 ICR 관련 변수를 넣은 모델과 뺀 모델, 그리고 단순 기준선을 비교한다.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
import warnings

import shap
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "processed" / "panel.csv"
FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
SEED = 42
warnings.filterwarnings("ignore", category=RuntimeWarning)

for name in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"]:
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams.update({
    "axes.unicode_minus": False, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9a9a9a",
    "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True, "legend.frameon": False,
    "axes.titlesize": 11, "axes.titleweight": "bold",
})
BLUE, ORANGE, GRAY, INK = "#257de0", "#f47230", "#9c9c9c", "#191919"

LABELS = {
    "op_margin": "영업이익률", "roa": "ROA", "liab_to_assets": "부채/자산", "borrowing_dep": "차입금의존도",
    "current_ratio": "유동비율", "cash_ratio": "현금/자산", "ocf_to_liab": "영업현금흐름/부채",
    "re_to_assets": "이익잉여금/자산", "log_assets": "기업 규모(log 자산)", "sales_growth": "매출액 증가율",
    "d_op_margin": "Δ영업이익률", "d_borrowing_dep": "Δ차입금의존도", "d_liab_to_assets": "Δ부채/자산",
    "capital_impaired": "자본잠식", "kosdaq": "코스닥", "icr_capped": "이자보상배율",
    "icr_below1": "ICR<1 (t)", "icr_below1_lag1": "ICR<1 (t-1)",
}
BASE_FEATURES = ["op_margin", "roa", "liab_to_assets", "borrowing_dep", "current_ratio", "cash_ratio",
                 "ocf_to_liab", "re_to_assets", "log_assets", "sales_growth", "d_op_margin",
                 "d_borrowing_dep", "d_liab_to_assets", "capital_impaired", "kosdaq"]
CONTINUOUS = [f for f in BASE_FEATURES + ["icr_capped"] if f not in ("capital_impaired", "kosdaq")]

summary = []
tuned = []


def note(msg=""):
    print(msg)
    summary.append(msg)


# ---------------------------------------------------------------- 데이터 준비
def by_offset(p, col, k):
    """같은 기업의 k년 뒤(+) 또는 k년 전(-) 값. 해당 연도가 없으면 결측."""
    other = p[["stock_code", "year", col]].copy()
    other["year"] = other["year"] - k
    return p[["stock_code", "year"]].merge(other, on=["stock_code", "year"], how="left")[col].values


def prepare():
    p = pd.read_csv(PANEL, dtype={"stock_code": str, "industry_2digit": str}, low_memory=False)
    p = p.sort_values(["stock_code", "year"]).reset_index(drop=True)
    p["liab_to_assets"] = p["total_liabilities"] / p["total_assets"]      # 자본잠식이어도 계산 가능
    p["d_liab_to_assets"] = p["liab_to_assets"] - by_offset(p, "liab_to_assets", -1)
    p["kosdaq"] = (p["market"] == "KOSDAQ").astype(int)
    p["capital_impaired"] = p["capital_impaired"].astype(int)
    # ICR: 극단값을 -10~50으로 자르고, 무차입 기업은 이자 부담이 없으므로 상한값 부여
    p["icr_capped"] = p["icr"].clip(-10, 50)
    p.loc[p["no_interest"], "icr_capped"] = 50
    p["icr_below1_lag1"] = by_offset(p, "icr_below1", -1)
    p["zombie_t3"] = by_offset(p, "zombie", 3)
    p["early_warning"] = np.where(p["icr_below1"] == 0, p["zombie_t3"], np.nan)
    return p


TASKS = {
    "A": dict(name="A. 다음 해 신규 진입", target="zombie_entry_next",
              train=(2017, 2021), test=(2022, 2024),
              icr_features=["icr_capped", "icr_below1", "icr_below1_lag1"]),
    "B": dict(name="B. 3년 뒤 진입 조기경보", target="early_warning",
              train=(2015, 2019), test=(2020, 2022),
              icr_features=["icr_capped", "icr_below1_lag1"]),
}


# 후보 설정. 검증(테스트) 데이터는 보지 않고, 학습 기간의 마지막 2년으로만 고른다
GRID = {
    "로지스틱 회귀": [{"C": c} for c in (0.05, 0.5, 5.0)],
    "랜덤포레스트": [{"min_samples_leaf": m} for m in (10, 30, 60)],
    "XGBoost": [{"max_depth": d, "min_child_weight": w} for d in (2, 3, 4) for w in (5, 20)],
}


def make_model(mname, pos_weight, **kw):
    if mname == "로지스틱 회귀":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(class_weight="balanced", max_iter=3000, C=kw["C"]))
    if mname == "랜덤포레스트":
        return make_pipeline(SimpleImputer(strategy="median"),
                             RandomForestClassifier(n_estimators=500, min_samples_leaf=kw["min_samples_leaf"],
                                                    max_features="sqrt", class_weight="balanced_subsample",
                                                    n_jobs=-1, random_state=SEED))
    return XGBClassifier(n_estimators=300, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                         max_depth=kw["max_depth"], min_child_weight=kw["min_child_weight"],
                         scale_pos_weight=pos_weight, eval_metric="aucpr", random_state=SEED, n_jobs=-1)


def tune(mname, tr, feats, target, train_years):
    """학습 기간을 앞부분(내부 학습)과 마지막 2년(내부 검증)으로 나눠 PR-AUC가 가장 높은 설정을 고른다."""
    cut = train_years[1] - 1
    a, b = tr[tr["year"] < cut], tr[tr["year"] >= cut]
    ya, yb = a[target].astype(int).values, b[target].astype(int).values
    Xa, Xb = winsorize(a[feats], b[feats], CONTINUOUS)
    pw = (ya == 0).sum() / max(ya.sum(), 1)
    best, best_ap = None, -1
    for kw in GRID[mname]:
        m = make_model(mname, pw, **kw).fit(Xa, ya)
        ap = average_precision_score(yb, m.predict_proba(Xb)[:, 1])
        if ap > best_ap:
            best, best_ap = kw, ap
    return best, best_ap


def winsorize(train, test, cols):
    """학습 데이터의 1%, 99% 분위수로 양쪽을 자른다 (검증 데이터 정보는 쓰지 않음)."""
    train, test = train.copy(), test.copy()
    for c in cols:
        if c in train:
            lo, hi = train[c].quantile([0.01, 0.99])
            train[c], test[c] = train[c].clip(lo, hi), test[c].clip(lo, hi)
    return train, test


def top_k_metrics(y, score, share=0.10):
    """위험 점수 상위 10% 기업에 경보를 낸다고 가정했을 때 정밀도와 재현율."""
    k = int(np.ceil(len(y) * share))
    flagged = np.argsort(-score, kind="stable")[:k]
    hits = y[flagged].sum()
    return hits / k, hits / y.sum()


def evaluate(y, score):
    p10, r10 = top_k_metrics(y, score)
    return {"PR-AUC": average_precision_score(y, score), "ROC-AUC": roc_auc_score(y, score),
            "정밀도@상위10%": p10, "재현율@상위10%": r10}


# ---------------------------------------------------------------- 실행
def run_task(p, key):
    t = TASKS[key]
    d = p[p[t["target"]].notna()].copy()
    tr = d[d["year"].between(*t["train"])]
    te = d[d["year"].between(*t["test"])]
    y_tr, y_te = tr[t["target"]].astype(int).values, te[t["target"]].astype(int).values
    note(f"\n[{t['name']}]")
    note(f"  학습 t={t['train'][0]}~{t['train'][1]}: {len(tr):,}건 (진입 {y_tr.sum():,}건, {y_tr.mean():.1%})")
    note(f"  검증 t={t['test'][0]}~{t['test'][1]}: {len(te):,}건 (진입 {y_te.sum():,}건, {y_te.mean():.1%})")

    rows, fitted, scores = [], {}, {}
    # 기준선
    if key == "A":
        rule = ((te["icr_below1"] == 1) & (te["icr_below1_lag1"] == 1)).astype(float).values
        m = evaluate(y_te, rule)
        m["정밀도@상위10%"], m["재현율@상위10%"] = y_te[rule == 1].mean(), y_te[rule == 1].sum() / y_te.sum()
        rows.append({"변수": "기준선", "모델": "규칙: 2년 연속 ICR<1", **m})
        note(f"  (기준선 규칙은 상위 10%가 아니라 규칙에 해당하는 {int(rule.sum()):,}건 전체로 정밀도·재현율 계산)")
    icr_rank = -te["icr_capped"].fillna(50).values
    rows.append({"변수": "기준선", "모델": "ICR 낮은 순 정렬", **evaluate(y_te, icr_rank)})
    scores[("기준선", "ICR 낮은 순 정렬")] = icr_rank

    pos_weight = (y_tr == 0).sum() / max(y_tr.sum(), 1)
    for variant, feats in [("ICR 포함", BASE_FEATURES + t["icr_features"]), ("ICR 제외", BASE_FEATURES)]:
        Xtr, Xte = winsorize(tr[feats], te[feats], CONTINUOUS)
        for mname in GRID:
            kw, val_ap = tune(mname, tr, feats, t["target"], t["train"])
            tuned.append({"문제": t["name"], "변수": variant, "모델": mname, "선택한 설정": str(kw),
                          "내부검증 PR-AUC": round(val_ap, 3)})
            model = make_model(mname, pos_weight, **kw).fit(Xtr, y_tr)
            s = model.predict_proba(Xte)[:, 1]
            rows.append({"변수": variant, "모델": mname, **evaluate(y_te, s)})
            fitted[(variant, mname)] = (model, Xtr, Xte)
            scores[(variant, mname)] = s

    res = pd.DataFrame(rows)
    res.insert(0, "문제", t["name"])
    note(res.drop(columns="문제").to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    note(f"  ※ PR-AUC의 무작위 기준값 = 검증 데이터 진입 비율 {y_te.mean():.3f}")
    return res, fitted, scores, y_te


def plot_performance(res_all):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
    for ax, (task, res) in zip(axes, res_all.groupby("문제", sort=False)):
        models = ["로지스틱 회귀", "랜덤포레스트", "XGBoost"]
        x = np.arange(len(models))
        for j, (variant, c) in enumerate([("ICR 포함", BLUE), ("ICR 제외", ORANGE)]):
            v = [res[(res["변수"] == variant) & (res["모델"] == m)]["PR-AUC"].iloc[0] for m in models]
            bars = ax.bar(x + (j - 0.5) * 0.36, v, width=0.34, color=c, label=variant)
            for b, val in zip(bars, v):
                ax.text(b.get_x() + b.get_width() / 2, val + 0.01, f"{val:.2f}", ha="center", fontsize=8.5)
        base = res[res["모델"] == "ICR 낮은 순 정렬"]["PR-AUC"].iloc[0]
        ax.axhline(base, color=GRAY, ls="--", lw=1.2)
        ax.text(2.55, base, " ICR 정렬\n 기준선", va="center", fontsize=8.5, color="#555555")
        ax.set_xticks(x, models)
        ax.set_xlim(-0.6, 3.1)
        ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
        ax.set_title(task, loc="left")
        ax.set_ylabel("PR-AUC (검증 기간)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=2, fontsize=9.5, frameon=False)
    fig.suptitle("그림 7. 모델별 예측 성능 (PR-AUC, 높을수록 좋음)", x=0.01, ha="left",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "fig7_model_performance.png")
    plt.close(fig)


def plot_pr_curves(scores, y, prevalence):
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for key, c, ls, lab in [(("ICR 포함", "XGBoost"), BLUE, "-", "XGBoost (ICR 포함)"),
                            (("ICR 제외", "XGBoost"), ORANGE, "-", "XGBoost (ICR 제외)"),
                            (("ICR 포함", "로지스틱 회귀"), BLUE, ":", "로지스틱 회귀 (ICR 포함)"),
                            (("기준선", "ICR 낮은 순 정렬"), GRAY, "--", "기준선: ICR 낮은 순")]:
        pr, rc, _ = precision_recall_curve(y, scores[key])
        ax.plot(rc, pr, color=c, ls=ls, lw=2, label=f"{lab}  AP={average_precision_score(y, scores[key]):.2f}")
    ax.axhline(prevalence, color=GRAY, lw=1)
    ax.text(0.55, prevalence - 0.035, f"무작위로 고를 때 정밀도 {prevalence:.1%}", ha="left", fontsize=8.5, color="#555555")
    ax.set_xlabel("재현율 (실제 진입 기업 중 잡아낸 비율)")
    ax.set_ylabel("정밀도 (경보 중 실제 진입 비율)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.set_title("그림 8. 조기경보 모델(B)의 정밀도-재현율 곡선", loc="left")
    fig.savefig(FIG / "fig8_pr_curve_b.png")
    plt.close(fig)


def shap_analysis(model, Xtr, Xte, title, fname, csvname):
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(Xte)
    imp = pd.DataFrame({
        "feature": Xte.columns,
        "mean_abs_shap": np.abs(sv).mean(axis=0),
        # 변수 값이 클수록 위험이 커지는지(+) 작아지는지(-): 변수 값과 SHAP 값의 순위 상관
        # (두 값을 같은 행끼리 비교하도록 인덱스를 버리고 배열로 계산)
        "direction": [spearmanr(Xte[c].to_numpy(dtype=float), sv[:, i], nan_policy="omit")[0]
                      for i, c in enumerate(Xte.columns)],
    }).sort_values("mean_abs_shap", ascending=False)
    imp["label"] = imp["feature"].map(LABELS)
    imp.to_csv(RES / csvname, index=False, encoding="utf-8-sig")

    top = imp.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    colors = [GRAY if abs(d) < 0.3 else (ORANGE if d > 0 else BLUE) for d in top["direction"]]
    ax.barh(top["label"], top["mean_abs_shap"], color=colors, height=0.6)
    for i, (v, d) in enumerate(zip(top["mean_abs_shap"], top["direction"])):
        txt = "방향 불분명" if abs(d) < 0.3 else ("값↑ 위험↑" if d > 0 else "값↑ 위험↓")
        ax.text(v, i, f"  {txt} ({d:+.2f})", va="center", fontsize=8.5, color="#444444")
    ax.set_xlim(0, top["mean_abs_shap"].max() * 1.35)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("평균 |SHAP| (예측에 미친 영향의 크기)")
    ax.set_title(title, loc="left")
    fig.savefig(FIG / fname)
    plt.close(fig)
    return imp


def main():
    p = prepare()
    note("=" * 60)
    note("Q3. 재무지표로 한계기업 진입을 얼마나 정확히 예측할 수 있는가")
    note("=" * 60)
    results, store = [], {}
    for key in TASKS:
        res, fitted, scores, y_te = run_task(p, key)
        results.append(res)
        store[key] = (fitted, scores, y_te)
    res_all = pd.concat(results, ignore_index=True)
    res_all.to_csv(RES / "q3_performance.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(tuned).to_csv(RES / "q3_tuning.csv", index=False, encoding="utf-8-sig")
    plot_performance(res_all)

    fitted_b, scores_b, y_b = store["B"]
    plot_pr_curves(scores_b, y_b, y_b.mean())

    note("\n[조기경보 모델(B) 변수 중요도: XGBoost, SHAP]")
    for variant, fname, csvname, label in [
        ("ICR 포함", "fig9_shap_b.png", "q3_shap_b_icr.csv", "ICR 포함"),
        ("ICR 제외", "fig9b_shap_b_noicr.png", "q3_shap_b_noicr.csv", "ICR 제외"),
    ]:
        model, Xtr, Xte = fitted_b[(variant, "XGBoost")]
        imp = shap_analysis(model, Xtr, Xte, f"그림 9. 조기경보 모델 변수 중요도 (XGBoost, {label})", fname, csvname)
        note(f"  {label}: " + ", ".join(
            f"{r.label}({r.direction:+.2f})" for r in imp.head(8).itertuples()))
    note("  (괄호 = 변수 값과 SHAP 값의 순위상관. +면 값이 클수록 위험↑, |값|<0.3이면 방향 불분명)")

    # 로지스틱 회귀 표준화 계수 (해석용, B · ICR 제외)
    model, Xtr, _ = fitted_b[("ICR 제외", "로지스틱 회귀")]
    coef = pd.DataFrame({"feature": Xtr.columns, "coef": model[-1].coef_[0]})
    coef["label"] = coef["feature"].map(LABELS)
    coef = coef.reindex(coef["coef"].abs().sort_values(ascending=False).index)
    coef.to_csv(RES / "q3_logit_coef_b.csv", index=False, encoding="utf-8-sig")
    note("\n[조기경보 로지스틱 회귀 표준화 계수 (ICR 제외), 절댓값 상위 6개]")
    note("  " + ", ".join(f"{r.label} {r.coef:+.2f}" for r in coef.head(6).itertuples()))

    (RES / "q3_summary.txt").write_text("\n".join(summary), encoding="utf-8")
    print("\n저장: results/q3_*.csv, results/q3_summary.txt, figures/fig7~9")


if __name__ == "__main__":
    main()
