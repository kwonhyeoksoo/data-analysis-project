"""4단계: ValueSearch 엑셀 + DART 기업 목록 → 분석용 기업-연도 패널 만들기.

실행: python src/03_build_dataset.py

입력
- data/raw/valuesearch/*.xlsx      ValueSearch Massive Download 파일 전부 (이름은 상관없음)
- data/processed/corp_list.csv     01번 스크립트 결과 (시장·업종, 12월 결산·비금융 필터 완료)

출력
- data/processed/panel.csv         1행 = 1개 기업의 1개 사업연도
- data/processed/quality_report.txt 단계별 건수·결측률·검증 결과 (보고서용)

처리 순서
1) 엑셀마다 컬럼 이름 "2024/Annual S26110.이자비용 (연결)"을 읽어 연도·항목·연결/개별을 구분
2) 기업-연도마다 연결 기준이 있으면 연결, 없으면 개별 기준 사용 (항목을 섞지 않음)
3) DART 기업 목록과 종목코드로 결합 → 분석 대상만 남김
4) 재무비율, 이자보상배율(ICR), 한계기업 여부, 예측 타깃 생성
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
VS_DIR = ROOT / "data" / "raw" / "valuesearch"
PROC_DIR = ROOT / "data" / "processed"
CORP_LIST = PROC_DIR / "corp_list.csv"
OUT_PANEL = PROC_DIR / "panel.csv"
OUT_REPORT = PROC_DIR / "quality_report.txt"

YEARS = range(2015, 2026)

# ValueSearch 항목 이름 → 변수명. 이자비용은 이름이 같은 항목이 2개라 코드로 구분
NAME_MAP = {
    "수익": "revenue",
    "총당기순이익": "net_income",          # 연결: 지배+비지배 합계
    "당기순이익(손실)": "net_income",      # 개별
    "영업이익(손실)": "operating_income",
    "자산총계": "total_assets",
    "부채총계": "total_liabilities",
    "자본총계": "total_equity",
    "유동자산(계)": "current_assets",
    "유동부채(계)": "current_liabilities",
    "현금및현금성자산": "cash",
    "이익잉여금": "retained_earnings",
    "단기차입금": "st_borrowings",
    "장기차입금(계)": "lt_borrowings",
    "장기사채(계)": "bonds",
    "사채": "bonds_plain",                 # 장기사채(계)가 없을 때만 대체용
    "유동성장기부채": "current_ltd",
    "영업활동으로인한현금흐름": "operating_cf",
    "영업이익이자보상비율": "icr_vs",       # 검증용 (ValueSearch가 계산한 ICR)
}
CODE_MAP = {
    "S26110": "interest_expense",          # 이자비용 (ValueSearch ICR 계산 기준) → 주 변수
    "161226": "interest_expense_acct",     # 이자비용 (계정 기준) → 비교용
}
COL_RE = re.compile(r"^(\d{4})/Annual (\S+?)\.(.+?)( \(연결\))?$")

# KSIC(10차) 중분류 2자리 → 대분류 이름
KSIC_SECTION = [
    (1, 3, "농림어업"), (5, 8, "광업"), (10, 34, "제조업"), (35, 35, "전기·가스"),
    (36, 39, "수도·폐기물"), (41, 42, "건설업"), (45, 47, "도소매업"), (49, 52, "운수·창고"),
    (55, 56, "숙박·음식"), (58, 63, "정보통신업"), (64, 66, "금융·보험"), (68, 68, "부동산업"),
    (70, 73, "전문·과학·기술"), (74, 76, "사업지원·임대"), (84, 84, "공공행정"), (85, 85, "교육"),
    (86, 87, "보건·복지"), (90, 91, "예술·스포츠·여가"), (94, 96, "기타 서비스"),
]

log_lines = []


def log(msg=""):
    print(msg)
    log_lines.append(msg)


# ---------------------------------------------------------------- 1. 읽기
def read_vs_file(path: Path) -> pd.DataFrame:
    """엑셀 1개 → (stock_code, year, fs, var, value) 긴 형태."""
    df = pd.read_excel(path, header=2, dtype={"종목코드": str})
    df = df[df["종목코드"].notna()]
    out = []
    for col in df.columns[3:]:
        m = COL_RE.match(str(col))
        if not m:
            continue
        year, code, name, cfs = int(m.group(1)), m.group(2), m.group(3).strip(), m.group(4)
        var = CODE_MAP.get(code) or NAME_MAP.get(name)
        if var is None:
            log(f"  [알 수 없는 항목, 건너뜀] {path.name}: {col}")
            continue
        part = pd.DataFrame({
            "stock_code": df["종목코드"].str.lstrip("A"),
            "vs_name": df["종목명"],
            "year": year,
            "fs": "CFS" if cfs else "OFS",
            "var": var,
            "value": pd.to_numeric(df[col], errors="coerce"),
        })
        out.append(part.dropna(subset=["value"]))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def load_valuesearch() -> pd.DataFrame:
    files = sorted(VS_DIR.glob("*.xlsx"))
    if not files:
        raise SystemExit(f"{VS_DIR} 에 엑셀 파일이 없습니다.")
    log(f"[1] ValueSearch 파일 {len(files)}개 읽기")
    long = pd.concat([read_vs_file(f) for f in files], ignore_index=True)
    # 같은 항목이 두 파일에 있으면(예: 장기차입금(계) 중복) 하나만 남김
    long = long.drop_duplicates(["stock_code", "year", "fs", "var"])
    wide = long.pivot_table(index=["stock_code", "year", "fs"], columns="var", values="value", aggfunc="first")
    wide = wide.reset_index()
    names = long.drop_duplicates("stock_code").set_index("stock_code")["vs_name"]
    wide["vs_name"] = wide["stock_code"].map(names)
    log(f"    연결/개별 포함 기업-연도 행 {len(wide):,}개, 기업 {wide['stock_code'].nunique():,}개")
    return wide


# ---------------------------------------------------------------- 2. 연결/개별 선택
def choose_basis(wide: pd.DataFrame) -> pd.DataFrame:
    """기업-연도마다 연결(자산총계 있음) 우선, 없으면 개별."""
    wide = wide[wide["total_assets"].notna() & (wide["total_assets"] > 0)].copy()
    wide["fs_rank"] = (wide["fs"] != "CFS").astype(int)  # CFS=0, OFS=1
    wide = wide.sort_values(["stock_code", "year", "fs_rank"])
    panel = wide.drop_duplicates(["stock_code", "year"]).drop(columns="fs_rank")
    log(f"[2] 연결 우선 선택 후 기업-연도 {len(panel):,}개 "
        f"(연결 {(panel['fs'] == 'CFS').sum():,} / 개별 {(panel['fs'] == 'OFS').sum():,})")
    return panel


# ---------------------------------------------------------------- 3. 기업 목록 결합
def ksic_section(code2) -> str:
    try:
        n = int(code2)
    except (TypeError, ValueError):
        return "미분류"
    for lo, hi, name in KSIC_SECTION:
        if lo <= n <= hi:
            return name
    return "미분류"


def merge_corp_list(panel: pd.DataFrame) -> pd.DataFrame:
    if not CORP_LIST.exists():
        raise SystemExit("data/processed/corp_list.csv 가 없습니다. 01_build_corp_list.py 를 먼저 끝까지 실행하세요.")
    corps = pd.read_csv(CORP_LIST, dtype=str)
    corps["stock_code"] = corps["stock_code"].str.zfill(6)
    vs_firms = set(panel["stock_code"])
    merged = panel.merge(corps, on="stock_code", how="inner")
    merged["sector"] = merged["industry_2digit"].map(ksic_section)
    merged["year"] = merged["year"].astype(int)
    merged = merged[merged["year"].isin(YEARS)]
    missing = corps[~corps["stock_code"].isin(vs_firms)]
    log(f"[3] DART 기업 목록 {len(corps):,}개와 결합 → 기업 {merged['stock_code'].nunique():,}개, "
        f"기업-연도 {len(merged):,}개")
    log(f"    DART 목록에는 있지만 ValueSearch에 없는 기업 {len(missing):,}개 (예: {', '.join(missing['corp_name'].head(5))})")
    return merged


# ---------------------------------------------------------------- 4. 변수 만들기
def safe_div(a, b, positive_den=True):
    b = b.where(b > 0) if positive_den else b.where(b != 0)
    return a / b


def lag(df, col):
    """같은 기업의 직전 연도 값 (연도가 1년 차이일 때만)."""
    prev = df.groupby("stock_code")[col].shift(1)
    gap = df["year"] - df.groupby("stock_code")["year"].shift(1)
    return prev.where(gap == 1)


def lead(df, col):
    nxt = df.groupby("stock_code")[col].shift(-1)
    gap = df.groupby("stock_code")["year"].shift(-1) - df["year"]
    return nxt.where(gap == 1)


def build_variables(p: pd.DataFrame) -> pd.DataFrame:
    p = p.sort_values(["stock_code", "year"]).reset_index(drop=True)

    # 차입금 = 단기차입금 + 유동성장기부채 + 장기차입금 + 사채 (항목이 모두 비어 있으면 결측)
    if "bonds" in p and "bonds_plain" in p:
        p["bonds"] = p["bonds"].fillna(p["bonds_plain"])
    parts = [c for c in ["st_borrowings", "current_ltd", "lt_borrowings", "bonds"] if c in p]
    p["borrowings"] = p[parts].sum(axis=1, min_count=1)

    # 이자보상배율 (ICR)
    ie = p["interest_expense"]
    p["no_interest"] = (ie.isna() | (ie == 0)) & (p["borrowings"].fillna(0) <= 0)   # 무차입 기업
    p["interest_missing"] = (ie.isna() | (ie == 0)) & ~p["no_interest"]             # 빚은 있는데 이자비용 결측
    p["icr"] = safe_div(p["operating_income"], ie)
    p["icr_below1"] = np.where(p["icr"].notna(), (p["icr"] < 1).astype(float), np.nan)
    p.loc[p["no_interest"], "icr_below1"] = 0.0   # 무차입 = 이자 부담 없음 → 정상

    # 재무비율
    p["op_margin"] = safe_div(p["operating_income"], p["revenue"])
    p["roa"] = safe_div(p["net_income"], p["total_assets"])
    p["capital_impaired"] = p["total_equity"] <= 0                                 # 자본잠식
    p["debt_ratio"] = safe_div(p["total_liabilities"], p["total_equity"])          # 자본잠식이면 결측
    p["borrowing_dep"] = safe_div(p["borrowings"], p["total_assets"])
    p["current_ratio"] = safe_div(p["current_assets"], p["current_liabilities"])
    p["cash_ratio"] = safe_div(p["cash"], p["total_assets"])
    p["ocf_to_liab"] = safe_div(p["operating_cf"], p["total_liabilities"])
    p["re_to_assets"] = safe_div(p["retained_earnings"], p["total_assets"])
    p["log_assets"] = np.log(p["total_assets"])
    p["sales_growth"] = safe_div(p["revenue"] - lag(p, "revenue"), lag(p, "revenue"))
    p["d_debt_ratio"] = p["debt_ratio"] - lag(p, "debt_ratio")
    p["d_op_margin"] = p["op_margin"] - lag(p, "op_margin")
    p["d_borrowing_dep"] = p["borrowing_dep"] - lag(p, "borrowing_dep")

    # 한계기업: t-2, t-1, t 세 해가 모두 관측된 경우에만 판정
    #   세 해 모두 ICR<1 → 1, 아니면 0. 한 해라도 없으면 결측 (2015·2016년은 항상 결측)
    b0, b1 = p["icr_below1"], lag(p, "icr_below1")
    p["_b1"] = b1
    b2 = lag(p, "_b1")
    trio = pd.concat([b0, b1, b2], axis=1)
    p["zombie"] = np.where(trio.notna().all(axis=1), (trio == 1).all(axis=1).astype(float), np.nan)
    p = p.drop(columns="_b1")

    # 예측 타깃: t년에 한계기업이 아닌 기업이 t+1년에 한계기업이 되면 1
    z_next = lead(p, "zombie")
    p["zombie_entry_next"] = np.where(p["zombie"] == 0, z_next, np.nan)
    # 대안 타깃 (표본이 부족할 때): t년 ICR≥1 → t+1년 ICR<1
    b_next = lead(p, "icr_below1")
    p["icr_drop_next"] = np.where(p["icr_below1"] == 0, b_next, np.nan)
    # 신규 진입 여부 (Q2 비교용): 올해 처음 한계기업이 된 기업
    p["zombie_new"] = np.where((p["zombie"] == 1) & (lag(p, "zombie") == 0), 1.0, 0.0)
    p.loc[p["zombie"].isna() | lag(p, "zombie").isna(), "zombie_new"] = np.nan
    return p


# ---------------------------------------------------------------- 5. 품질 점검
def quality_report(p: pd.DataFrame):
    log("\n[4] 주요 변수 결측률")
    for c in ["revenue", "operating_income", "interest_expense", "total_assets", "total_liabilities",
              "current_assets", "borrowings", "operating_cf", "icr"]:
        log(f"    {c:<20} {p[c].isna().mean():6.1%}")
    log(f"    무차입(정상 처리)    {p['no_interest'].sum():,}건 / 이자비용 결측(제외) {p['interest_missing'].sum():,}건"
        f" / 자본잠식 {p['capital_impaired'].sum():,}건")

    log("\n[5] 검증: 직접 계산한 ICR vs ValueSearch 이자보상비율")
    t = p[p["icr"].notna() & p["icr_vs"].notna()]
    ok = (t["icr"] - t["icr_vs"]).abs() <= 0.02 * np.maximum(1, t["icr_vs"].abs())
    log(f"    비교 {len(t):,}건 중 2% 이내 일치 {ok.mean():.1%}")
    agree = ((t["icr"] < 1) == (t["icr_vs"] < 1)).mean()
    log(f"    ICR<1 여부(한계 판정에 실제로 쓰는 값) 일치 {agree:.1%}")
    if "interest_expense_acct" in p:
        t2 = p[p["interest_expense"].notna() & p["interest_expense_acct"].notna()]
        rel = (t2["interest_expense"] - t2["interest_expense_acct"]).abs() / t2[["interest_expense", "interest_expense_acct"]].abs().max(axis=1)
        log(f"    이자비용 두 항목(S26110 vs 161226) 1% 이내 일치 {(rel < 0.01).mean():.1%}")

    log("\n[6] 연도별 현황")
    g = p.groupby("year").agg(
        firms=("stock_code", "nunique"),
        icr_below1=("icr_below1", "mean"),
        zombie_rate=("zombie", "mean"),
        zombie_n=("zombie", "sum"),
        new_zombie=("zombie_new", "sum"),
        target_n=("zombie_entry_next", "count"),
        target_pos=("zombie_entry_next", "sum"),
    )
    log(f"    {'연도':<6}{'기업수':>7}{'ICR<1':>9}{'한계기업':>10}{'(개)':>7}{'신규':>6}{'타깃표본':>9}{'타깃=1':>8}")
    for y, r in g.iterrows():
        zr = f"{r.zombie_rate:.1%}" if pd.notna(r.zombie_rate) else "-"
        zn = f"{r.zombie_n:.0f}" if pd.notna(r.zombie_rate) else "-"
        tn = f"{int(r.target_n):,}" if r.target_n else "-"
        tp = f"{r.target_pos:.0f}" if r.target_n else "-"
        log(f"    {y:<6}{int(r.firms):>7,}{r.icr_below1:>9.1%}{zr:>10}{zn:>7}"
            f"{r.new_zombie:>6.0f}{tn:>9}{tp:>8}")
    log("    (한계기업은 3년 연속 기준이라 2017년부터, 예측 타깃은 다음 해가 필요해 2017~2024년에 정의됨)")
    pos = p["zombie_entry_next"].sum()
    log(f"    예측 타깃 전체: 표본 {p['zombie_entry_next'].notna().sum():,}건 중 신규 진입 {pos:.0f}건 "
        f"({pos / p['zombie_entry_next'].notna().sum():.1%})")


def main():
    vs = load_valuesearch()
    panel = choose_basis(vs)
    panel = merge_corp_list(panel)
    panel = build_variables(panel)
    quality_report(panel)

    front = ["stock_code", "corp_code", "corp_name", "market", "sector", "industry_2digit", "year", "fs"]
    cols = front + [c for c in panel.columns if c not in front and c != "vs_name"]
    panel[cols].to_csv(OUT_PANEL, index=False, encoding="utf-8-sig")
    OUT_REPORT.write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\n저장: {OUT_PANEL}\n      {OUT_REPORT}")


if __name__ == "__main__":
    main()
