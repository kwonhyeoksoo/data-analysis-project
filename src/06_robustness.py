"""7단계: 견고성 점검. 주요 결과가 분석 선택에 따라 바뀌지 않는지 확인한다.

실행: python src/06_robustness.py
입력: data/processed/panel.csv
출력: results/robust_*.csv, results/robust_summary.txt

1) 이자비용 정의 변경: S26110 대신 161226(계정 기준) 항목으로 ICR과 한계기업을 다시 계산
2) 연구개발업(KSIC 70, 대부분 바이오) 제외
3) 업종·연도 통제: 조기경보 정답(3년 뒤 한계기업)을 진입 전 지표로 설명하는 로지스틱 회귀에
   업종(KSIC 중분류)과 연도 고정효과를 넣어도 Q2의 방향이 유지되는지
1)과 2)에서는 연도별 한계기업 비율과 조기경보 모델(B, ICR 제외, 랜덤포레스트) 성능을 원래 결과와 비교한다.
"""
import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import average_precision_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

# 05번 스크립트의 데이터 준비·모델 함수를 그대로 재사용
spec = importlib.util.spec_from_file_location("m5", ROOT / "src" / "05_model_q3.py")
m5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m5)

summary = []


def note(msg=""):
    print(msg)
    summary.append(msg)


def rebuild_zombie(p, interest_col):
    """주어진 이자비용 열로 ICR → 한계기업 → 조기경보 정답을 다시 만든다 (03번과 같은 규칙)."""
    p = p.copy()
    ie = p[interest_col]
    no_int = (ie.isna() | (ie == 0)) & (p["borrowings"].fillna(0) <= 0)
    icr = p["operating_income"] / ie.where(ie > 0)
    p["icr"] = icr
    p["icr_below1"] = np.where(icr.notna(), (icr < 1).astype(float), np.nan)
    p.loc[no_int, "icr_below1"] = 0.0
    p["no_interest"] = no_int
    b1 = m5.by_offset(p, "icr_below1", -1)
    b2 = m5.by_offset(p, "icr_below1", -2)
    trio = pd.DataFrame({"a": p["icr_below1"], "b": b1, "c": b2})
    p["zombie"] = np.where(trio.notna().all(axis=1), (trio == 1).all(axis=1).astype(float), np.nan)
    p["icr_capped"] = p["icr"].clip(-10, 50)
    p.loc[p["no_interest"], "icr_capped"] = 50
    p["zombie_t3"] = m5.by_offset(p, "zombie", 3)
    p["early_warning"] = np.where(p["icr_below1"] == 0, p["zombie_t3"], np.nan)
    return p


def model_b(p):
    """조기경보 모델 B (ICR 제외, 랜덤포레스트). 05번과 같은 기간·설정 선택 방식."""
    t = m5.TASKS["B"]
    d = p[p["early_warning"].notna()]
    tr, te = d[d["year"].between(*t["train"])], d[d["year"].between(*t["test"])]
    feats = m5.BASE_FEATURES
    kw, _ = m5.tune("랜덤포레스트", tr, feats, "early_warning", t["train"])
    Xtr, Xte = m5.winsorize(tr[feats], te[feats], m5.CONTINUOUS)
    y_tr, y_te = tr["early_warning"].astype(int).values, te["early_warning"].astype(int).values
    model = m5.make_model("랜덤포레스트", (y_tr == 0).sum() / y_tr.sum(), **kw).fit(Xtr, y_tr)
    s = model.predict_proba(Xte)[:, 1]
    p10, r10 = m5.top_k_metrics(y_te, s)
    return {"검증 표본": len(te), "진입": int(y_te.sum()), "진입 비율": y_te.mean(),
            "PR-AUC": average_precision_score(y_te, s), "PR-AUC/무작위": average_precision_score(y_te, s) / y_te.mean(),
            "정밀도@상위10%": p10, "재현율@상위10%": r10}


def main():
    base = m5.prepare()
    alt = rebuild_zombie(base, "interest_expense_acct")
    no_rd = base[base["industry_2digit"] != "70"]

    note("=" * 60)
    note("견고성 점검")
    note("=" * 60)

    # ---- 1) 이자비용 정의
    both = base[["stock_code", "year", "zombie"]].merge(
        alt[["stock_code", "year", "zombie"]], on=["stock_code", "year"], suffixes=("", "_alt"))
    both = both.dropna()
    agree = (both["zombie"] == both["zombie_alt"]).mean()
    note(f"\n[1] 이자비용을 161226 항목으로 바꿨을 때")
    note(f"  한계기업 판정 일치율 {agree:.1%} ({len(both):,}건 중 {int((both['zombie'] != both['zombie_alt']).sum()):,}건 다름)")

    # ---- 2) 연구개발업 제외
    rd_firms = base.loc[base["industry_2digit"] == "70", "stock_code"].nunique()
    note(f"\n[2] 연구개발업(KSIC 70) {rd_firms}개 기업 제외")

    yearly = pd.DataFrame({
        "원래": base.groupby("year")["zombie"].mean(),
        "이자비용 161226": alt.groupby("year")["zombie"].mean(),
        "연구개발업 제외": no_rd.groupby("year")["zombie"].mean(),
    }).dropna()
    yearly.to_csv(RES / "robust_yearly_zombie.csv", encoding="utf-8-sig")
    note("\n  연도별 한계기업 비율")
    note((yearly * 100).round(1).astype(str).add("%").to_string())

    perf = pd.DataFrame({
        "원래": model_b(base), "이자비용 161226": model_b(alt), "연구개발업 제외": model_b(no_rd),
    }).T
    perf.to_csv(RES / "robust_model_b.csv", encoding="utf-8-sig")
    note("\n  조기경보 모델 B (ICR 제외, 랜덤포레스트) 성능")
    note(perf.to_string(float_format=lambda v: f"{v:.3f}"))

    # ---- 3) 업종·연도 통제 로지스틱 회귀
    note("\n[3] 업종·연도 고정효과 로지스틱 회귀: 3년 뒤 한계기업 진입 ~ t년 지표")
    feats = ["op_margin", "roa", "liab_to_assets", "borrowing_dep", "current_ratio", "cash_ratio",
             "ocf_to_liab", "re_to_assets", "log_assets", "sales_growth"]
    d = base[base["early_warning"].notna()].dropna(subset=feats).copy()
    for c in feats:  # 1%·99% 윈저라이징 후 표준화 → 계수 = 1 표준편차 변화의 효과
        lo, hi = d[c].quantile([0.01, 0.99])
        d[c] = d[c].clip(lo, hi)
        d[c] = (d[c] - d[c].mean()) / d[c].std()
    ind = d["industry_2digit"].where(d["industry_2digit"].map(d["industry_2digit"].value_counts()) >= 30, "기타")
    rows = []
    for spec_name, extra in [("통제 없음", None), ("업종+연도 통제", True)]:
        X = d[feats]
        if extra:
            X = pd.concat([X, pd.get_dummies(ind, prefix="ind", drop_first=True, dtype=float),
                           pd.get_dummies(d["year"], prefix="yr", drop_first=True, dtype=float)], axis=1)
        fit = sm.Logit(d["early_warning"].astype(int), sm.add_constant(X)).fit(
            disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": d["stock_code"].astype("category").cat.codes})
        for c in feats:
            rows.append({"모형": spec_name, "변수": m5.LABELS.get(c, c), "계수": fit.params[c], "p-value": fit.pvalues[c]})
    reg = pd.DataFrame(rows).pivot(index="변수", columns="모형", values=["계수", "p-value"])
    reg = reg.reindex(columns=[("계수", "통제 없음"), ("p-value", "통제 없음"),
                               ("계수", "업종+연도 통제"), ("p-value", "업종+연도 통제")])
    reg.to_csv(RES / "robust_logit_fe.csv", encoding="utf-8-sig")
    note(f"  표본 {len(d):,}건, 진입 {int(d['early_warning'].sum())}건, 표준오차는 기업 단위 군집")
    note(reg.to_string(float_format=lambda v: f"{v:.3f}"))

    (RES / "robust_summary.txt").write_text("\n".join(summary), encoding="utf-8")
    print("\n저장: results/robust_*.csv, results/robust_summary.txt")


if __name__ == "__main__":
    main()
