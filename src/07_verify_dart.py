"""8단계: ValueSearch 값을 DART 원문 공시와 대조 (무작위 표본).

실행: python src/07_verify_dart.py          (기본 30개 기업-연도, API 약 30건 사용)
     python src/07_verify_dart.py --n 50
입력: data/processed/panel.csv, .env 의 DART_API_KEY
출력: results/verify_dart.csv (항목별 비교 전체), results/verify_dart_summary.txt

분석 데이터에서 기업-연도를 무작위로 뽑아, 같은 기준(연결/개별)의 DART 사업보고서 재무제표를
받아 자산총계·부채총계·자본총계·매출액·영업이익·당기순이익 6개 항목을 비교한다.
차이가 0.1% 이내 또는 100만 원 이내면 일치로 본다.
"""
import argparse

import numpy as np
import pandas as pd

from dart_common import PROC_DIR, ROOT, DartLimitExceeded, call_api, get_key

RES = ROOT / "results"
RES.mkdir(exist_ok=True)

# (패널 변수, DART account_id, 재무제표 구분, 계정명에 들어갈 대체 키워드)
ITEMS = [
    ("total_assets", "ifrs-full_Assets", ("BS",), ("자산총계",)),
    ("total_liabilities", "ifrs-full_Liabilities", ("BS",), ("부채총계",)),
    ("total_equity", "ifrs-full_Equity", ("BS",), ("자본총계",)),
    ("revenue", "ifrs-full_Revenue", ("IS", "CIS"), ("매출액", "수익(매출액)", "영업수익")),
    ("operating_income", "dart_OperatingIncomeLoss", ("IS", "CIS"), ("영업이익",)),
    ("net_income", "ifrs-full_ProfitLoss", ("IS", "CIS"), ("당기순이익",)),
]
LABEL = {"total_assets": "자산총계", "total_liabilities": "부채총계", "total_equity": "자본총계",
         "revenue": "매출액", "operating_income": "영업이익", "net_income": "당기순이익"}


def to_num(x):
    try:
        return float(str(x).replace(",", "").strip())
    except ValueError:
        return np.nan


def find_value(df, account_id, sj_divs, names):
    d = df[df["sj_div"].isin(sj_divs)]
    hit = d[d["account_id"] == account_id]
    if hit.empty:  # 표준 코드가 없으면 계정명으로 찾기
        for nm in names:
            hit = d[d["account_nm"].str.replace(" ", "", regex=False).str.startswith(nm)]
            if not hit.empty:
                break
    return to_num(hit["thstrm_amount"].iloc[0]) if not hit.empty else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    args = ap.parse_args()

    key = get_key()
    p = pd.read_csv(PROC_DIR / "panel.csv", dtype={"stock_code": str, "corp_code": str}, low_memory=False)
    p["corp_code"] = p["corp_code"].str.zfill(8)
    sample = p[p["year"].between(2016, 2025)].sample(n=args.n, random_state=2026)

    rows = []
    try:
        for i, r in enumerate(sample.itertuples(), 1):
            data = call_api("fnlttSinglAcntAll.json", {"corp_code": r.corp_code, "bsns_year": str(r.year),
                                                       "reprt_code": "11011", "fs_div": r.fs}, key)
            status = data.get("status")
            dart = pd.DataFrame(data.get("list", [])) if status == "000" else pd.DataFrame()
            for var, aid, sj, names in ITEMS:
                vs = getattr(r, var)
                dv = find_value(dart, aid, sj, names) if not dart.empty else np.nan
                if np.isnan(dv) or pd.isna(vs):
                    result = "비교 불가"
                else:
                    diff = abs(vs - dv)
                    result = "일치" if diff <= max(1e6, 0.001 * abs(dv)) else "불일치"
                rows.append({"corp_name": r.corp_name, "year": r.year, "fs": r.fs, "항목": LABEL[var],
                             "ValueSearch": vs, "DART": dv, "차이": (vs - dv) if not np.isnan(dv) else np.nan,
                             "결과": result, "DART 상태": status})
            print(f"  {i}/{len(sample)} {r.corp_name} {r.year} ({r.fs}) → DART {status}")
    except DartLimitExceeded:
        print("일일 한도 초과. 받은 것까지만 정리합니다.")

    res = pd.DataFrame(rows)
    res.to_csv(RES / "verify_dart.csv", index=False, encoding="utf-8-sig")
    comp = res[res["결과"] != "비교 불가"]
    lines = [
        f"DART 원문 대조: 무작위 {res[['corp_name', 'year']].drop_duplicates().shape[0]}개 기업-연도, "
        f"비교 가능 {len(comp)}개 항목 중 일치 {(comp['결과'] == '일치').sum()}개 ({(comp['결과'] == '일치').mean():.1%})",
        "", "항목별 일치율:",
    ]
    for item, g in comp.groupby("항목"):
        lines.append(f"  {item:<6} {(g['결과'] == '일치').mean():6.1%}  ({len(g)}건)")
    lines.append(f"\n비교 불가(DART에서 값을 못 찾음) {(res['결과'] == '비교 불가').sum()}건")
    bad = comp[comp["결과"] == "불일치"]
    if len(bad):
        lines.append("\n불일치 목록 (원인을 직접 확인할 것):")
        lines.append(bad[["corp_name", "year", "fs", "항목", "ValueSearch", "DART"]].to_string(
            index=False, float_format=lambda v: f"{v:,.0f}"))
    text = "\n".join(lines)
    print("\n" + text)
    (RES / "verify_dart_summary.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
