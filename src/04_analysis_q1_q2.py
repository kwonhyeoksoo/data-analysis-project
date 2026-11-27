"""5단계: Q1(분포·추이)과 Q2(사전 징후) 분석 → 그래프와 표.

실행: python src/04_analysis_q1_q2.py
입력: data/processed/panel.csv (03번 결과)
출력: figures/*.png  (보고서에 넣을 그래프)
      results/*.csv  (보고서 표의 원자료)
      results/summary.txt (핵심 수치 요약)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "processed" / "panel.csv"
FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

# ---------------------------------------------------------------- 스타일
for name in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"]:
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams.update({
    "axes.unicode_minus": False, "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9a9a9a",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelcolor": "#444444",
    "xtick.color": "#555555", "ytick.color": "#555555", "legend.frameon": False,
})
BLUE, ORANGE, GRAY, INK, SUB = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"
HIKE = (2022, 2023)  # 기준금리 인상기 (2021.8 인상 시작, 2022년 7회 인상, 2023.1 3.50%)

# 한국은행 기준금리, 연말 기준 (%). 출처: 한국은행 통화정책 > 기준금리 추이
# 제출 전 ECOS(ecos.bok.or.kr) 또는 한국은행 홈페이지에서 한 번 더 확인할 것
BASE_RATE = {2015: 1.50, 2016: 1.25, 2017: 1.50, 2018: 1.75, 2019: 1.25, 2020: 0.50,
             2021: 1.00, 2022: 3.25, 2023: 3.50, 2024: 3.00, 2025: 2.50}

# KSIC 중분류 이름 (분석 대상에 자주 나오는 것)
KSIC2 = {
    "10": "식료품", "11": "음료", "13": "섬유", "14": "의복", "17": "펄프·종이", "19": "석유정제",
    "20": "화학", "21": "의약품", "22": "고무·플라스틱", "23": "비금속광물", "24": "1차금속",
    "25": "금속가공", "26": "전자부품·컴퓨터", "27": "의료·정밀기기", "28": "전기장비",
    "29": "기타 기계", "30": "자동차", "31": "기타 운송장비", "32": "가구", "33": "기타 제품",
    "35": "전기·가스", "41": "종합건설", "42": "전문건설", "45": "자동차 판매", "46": "도매",
    "47": "소매", "49": "육상운송", "50": "수상운송", "52": "창고·운송서비스", "55": "숙박",
    "56": "음식점", "58": "출판·소프트웨어", "59": "영상·오디오", "60": "방송", "61": "통신",
    "62": "IT서비스", "63": "정보서비스", "68": "부동산", "70": "연구개발", "71": "전문서비스",
    "72": "엔지니어링", "73": "기타 과학기술", "75": "사업지원", "85": "교육", "86": "보건",
    "90": "창작·예술", "91": "스포츠·오락",
}

summary = []


def note(msg=""):
    print(msg)
    summary.append(msg)


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    note(f"  그림 저장: figures/{name}")


def pct_axis(ax):
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))


def shade_hike(ax):
    ax.axvspan(HIKE[0] - 0.5, HIKE[1] + 0.5, color="#f3f3f3", zorder=0, lw=0)


# ---------------------------------------------------------------- 데이터
p = pd.read_csv(PANEL, dtype={"stock_code": str, "industry_2digit": str})
p["industry_name"] = p["industry_2digit"].map(KSIC2).fillna("기타(" + p["industry_2digit"].astype(str) + ")")
zy = p[p["zombie"].notna()]           # 한계기업 판정 가능 (2017~2025)
YEARS_Z = sorted(zy["year"].unique())

note("=" * 60)
note("Q1. 한계기업은 어떻게 분포하고, 시기에 따라 어떻게 변했는가")
note("=" * 60)

# ---------------------------------------------------------------- Q1-1 연도별 추이
yr = p.groupby("year").agg(icr_below1=("icr_below1", "mean"), zombie=("zombie", "mean"),
                           firms=("stock_code", "nunique"), zombie_n=("zombie", "sum"),
                           new_zombie=("zombie_new", "sum")).reset_index()
yr["base_rate"] = yr["year"].map(BASE_RATE)
yr.to_csv(RES / "q1_yearly.csv", index=False, encoding="utf-8-sig")

fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.2, 5.4), sharex=True,
                              gridspec_kw={"height_ratios": [3, 1.1], "hspace": 0.12})
shade_hike(ax)
ax.plot(yr["year"], yr["icr_below1"], color=GRAY, lw=2, marker="o", ms=5, label="ICR < 1 (해당 연도)")
z = yr.dropna(subset=["zombie"])
ax.plot(z["year"], z["zombie"], color=BLUE, lw=2.4, marker="o", ms=6, label="한계기업 (3년 연속 ICR < 1)")
for _, r in yr.iterrows():
    if r.year in (2015, 2021, 2025):
        ax.annotate(f"{r.icr_below1:.1%}", (r.year, r.icr_below1), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=9, color=SUB)
for _, r in z.iterrows():
    if r.year in (2017, 2021, 2025):
        ax.annotate(f"{r.zombie:.1%}", (r.year, r.zombie), textcoords="offset points",
                    xytext=(0, -15), ha="center", fontsize=9, color=INK, fontweight="bold")
ax.text(np.mean(HIKE), 0.03, "금리 인상기", ha="center", fontsize=9, color=SUB)
ax.set_ylim(0, 0.5)
pct_axis(ax)
ax.set_ylabel("기업 비율")
ax.set_title("그림 1. 연도별 한계기업 비율 (코스피·코스닥 비금융 상장사)", loc="left")
ax.legend(loc="upper left")
shade_hike(ax2)
ax2.step(yr["year"], yr["base_rate"], where="mid", color=INK, lw=1.8)
ax2.set_ylim(0, 4)
ax2.set_ylabel("기준금리 (%)")
ax2.set_xticks(yr["year"])
save(fig, "fig1_yearly_trend.png")

r17, r21, r25 = (yr.set_index("year").loc[y] for y in (2017, 2021, 2025))
note(f"- 한계기업 비율: 2017년 {r17.zombie:.1%} → 2021년 {r21.zombie:.1%} → 2025년 {r25.zombie:.1%} "
     f"({r25.zombie_n:.0f}개 / {r25.firms:,.0f}개)")
note(f"- ICR<1 비율: 2021년 {r21.icr_below1:.1%} → 2023년 {yr.set_index('year').loc[2023].icr_below1:.1%} "
     f"→ 2025년 {r25.icr_below1:.1%}")
note(f"- 신규 한계기업: 2021~2023년 연평균 {yr.set_index('year').loc[2021:2023].new_zombie.mean():.0f}개 → "
     f"2024년 {yr.set_index('year').loc[2024].new_zombie:.0f}개, 2025년 {r25.new_zombie:.0f}개")

# ---------------------------------------------------------------- Q1-2 시장별
mk = zy.groupby(["year", "market"])["zombie"].mean().unstack()
mk.to_csv(RES / "q1_market.csv", encoding="utf-8-sig")
fig, ax = plt.subplots(figsize=(7.2, 3.6))
shade_hike(ax)
for m, c in [("KOSDAQ", ORANGE), ("KOSPI", BLUE)]:
    ax.plot(mk.index, mk[m], color=c, lw=2.2, marker="o", ms=5)
    ax.annotate(f"{m} {mk[m].iloc[-1]:.1%}", (mk.index[-1], mk[m].iloc[-1]), textcoords="offset points",
                xytext=(8, -3), fontsize=9, color=INK)
pct_axis(ax)
ax.set_xlim(2016.6, 2026.4)
ax.set_xticks(YEARS_Z)
ax.set_ylabel("한계기업 비율")
ax.set_title("그림 2. 시장별 한계기업 비율", loc="left")
save(fig, "fig2_market.png")
note(f"- 2025년 시장별: 코스닥 {mk.loc[2025, 'KOSDAQ']:.1%}, 코스피 {mk.loc[2025, 'KOSPI']:.1%} "
     f"(2017년 코스닥 {mk.loc[2017, 'KOSDAQ']:.1%}, 코스피 {mk.loc[2017, 'KOSPI']:.1%})")

# ---------------------------------------------------------------- Q1-3 업종별 (2021 → 2025)
ind = zy[zy["year"].isin([2021, 2025])].groupby(["industry_name", "year"]).agg(
    rate=("zombie", "mean"), n=("stock_code", "nunique")).unstack()
ind = ind[ind[("n", 2025)] >= 40].sort_values(("rate", 2025))
ind.columns = [f"{a}_{b}" for a, b in ind.columns]
ind.to_csv(RES / "q1_industry.csv", encoding="utf-8-sig")
overall25 = zy.loc[zy.year == 2025, "zombie"].mean()

fig, ax = plt.subplots(figsize=(7.2, 0.36 * len(ind) + 1.2))
y = np.arange(len(ind))
ax.hlines(y, ind["rate_2021"], ind["rate_2025"], color="#cfcfcf", lw=2.5, zorder=1)
ax.scatter(ind["rate_2021"], y, color=GRAY, s=40, zorder=2, label="2021년")
ax.scatter(ind["rate_2025"], y, color=BLUE, s=52, zorder=3, label="2025년")
ax.axvline(overall25, color=BLUE, lw=1, ls="--", alpha=0.6)
ax.text(overall25, -0.9, f" 전체 평균 {overall25:.1%} (2025)", color=BLUE, fontsize=9, va="center")
for i, (name, r) in enumerate(ind.iterrows()):
    ax.text(max(r["rate_2021"], r["rate_2025"]) + 0.015, i, f"{r['rate_2025']:.0%}", va="center", fontsize=8.5, color=INK)
ax.set_yticks(y, [f"{n} ({int(c)})" for n, c in zip(ind.index, ind["n_2025"])])
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.grid(axis="y", visible=False)
ax.set_xlabel("한계기업 비율 (괄호: 2025년 기업 수)")
ax.set_title("그림 3. 업종별 한계기업 비율 변화 (2021 → 2025, 기업 40개 이상 업종)", loc="left")
ax.set_ylim(-1.5, len(ind) - 0.5)
ax.legend(loc="lower right")
save(fig, "fig3_industry.png")
top = ind.sort_values("rate_2025", ascending=False).head(3)
note("- 2025년 한계기업 비율 상위 업종: " + ", ".join(f"{i} {r['rate_2025']:.0%}" for i, r in top.iterrows()))

# ---------------------------------------------------------------- Q1-4 규모별
zy = zy.copy()
zy["size_q"] = zy.groupby("year")["total_assets"].transform(lambda s: pd.qcut(s, 5, labels=False)) + 1
sz = zy.groupby("size_q")["zombie"].mean()
sz.to_csv(RES / "q1_size.csv", encoding="utf-8-sig")
fig, ax = plt.subplots(figsize=(7.2, 3.2))
bars = ax.bar(sz.index, sz.values, color=BLUE, width=0.62)
for b, v in zip(bars, sz.values):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.1%}", ha="center", fontsize=9, color=INK)
ax.set_xticks(sz.index, ["1분위\n(소형)", "2분위", "3분위", "4분위", "5분위\n(대형)"])
pct_axis(ax)
ax.grid(axis="x", visible=False)
ax.set_ylim(0, sz.max() * 1.15)
ax.set_ylabel("한계기업 비율")
ax.set_title("그림 4. 자산 규모 5분위별 한계기업 비율 (2017~2025 평균, 연도별 분위)", loc="left")
save(fig, "fig4_size.png")
note(f"- 자산 규모별: 소형 1분위 {sz.loc[1]:.1%} vs 대형 5분위 {sz.loc[5]:.1%}")

# ---------------------------------------------------------------- Q2 사전 징후 (이벤트 스터디)
note("\n" + "=" * 60)
note("Q2. 한계기업으로 진입하기 전 어떤 재무지표가 먼저 악화되는가")
note("=" * 60)
INDICATORS = [
    ("op_margin", "영업이익률", True), ("roa", "ROA", True), ("debt_ratio", "부채비율 (배)", False),
    ("borrowing_dep", "차입금의존도", True), ("current_ratio", "유동비율 (배)", False),
    ("ocf_to_liab", "영업현금흐름/부채", True), ("cash_ratio", "현금/자산", True),
    ("sales_growth", "매출액 증가율", True),
]
idx = p.set_index(["stock_code", "year"])
ev_rows = []
entries = p[p["zombie_new"] == 1][["stock_code", "year"]]
controls = p[(p["zombie"] == 0) & (p["icr_below1"] == 0)][["stock_code", "year"]]
for grp, base in [("신규 한계기업", entries), ("정상기업", controls)]:
    for k in range(-3, 1):
        keys = list(zip(base["stock_code"], base["year"] + k))
        vals = idx.reindex(keys)[[c for c, _, _ in INDICATORS]].reset_index(drop=True)
        vals["group"], vals["k"] = grp, k
        ev_rows.append(vals)
ev = pd.concat(ev_rows, ignore_index=True)
med = ev.groupby(["group", "k"])[[c for c, _, _ in INDICATORS]].median()
med.to_csv(RES / "q2_event_medians.csv", encoding="utf-8-sig")
note(f"- 신규 한계기업 {len(entries):,}건 (2018~2025년 진입), 비교군 정상기업-연도 {len(controls):,}건")

fig, axes = plt.subplots(2, 4, figsize=(11, 5.2), sharex=True)
for ax, (col, label, is_pct) in zip(axes.flat, INDICATORS):
    ax.axvspan(-2.5, 0.5, color="#f6f6f6", zorder=0, lw=0)
    for grp, c in [("정상기업", GRAY), ("신규 한계기업", ORANGE)]:
        s = med.loc[grp, col]
        ax.plot(s.index, s.values, color=c, lw=2.2, marker="o", ms=5, label=grp)
    ax.set_title(label, loc="left", fontsize=10)
    ax.set_xticks([-3, -2, -1, 0], ["T-3", "T-2", "T-1", "T"])
    if is_pct:
        lo, hi = ax.get_ylim()
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0 if hi - lo > 0.2 else 1))
h, l = axes.flat[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper right", ncol=2, fontsize=9.5, frameon=False)
fig.suptitle("그림 5. 한계기업 진입 전후 재무지표 중앙값 (T = 진입 연도, 음영 = ICR<1 구간)",
             x=0.01, ha="left", fontweight="bold", fontsize=11)
fig.tight_layout()
save(fig, "fig5_event_study.png")

# T-3 시점(아직 ICR≥1) 비교 검정 → 진짜 '조기' 신호
note("\n- [표] 진입 3년 전(T-3, 아직 ICR≥1인 시점) 지표 비교 · Mann-Whitney U 검정")
rows = []
for col, label, is_pct in INDICATORS:
    a = ev[(ev.group == "신규 한계기업") & (ev.k == -3)][col].dropna()
    b = ev[(ev.group == "정상기업") & (ev.k == -3)][col].dropna()
    if len(a) < 20:
        continue
    stat, pval = mannwhitneyu(a, b, alternative="two-sided")
    fmt = (lambda v: f"{v:.1%}") if is_pct else (lambda v: f"{v:.2f}")
    rows.append({"지표": label, "신규 한계기업 중앙값": fmt(a.median()), "정상기업 중앙값": fmt(b.median()),
                 "n(한계/정상)": f"{len(a)}/{len(b)}", "p-value": f"{pval:.2g}"})
tbl = pd.DataFrame(rows)
tbl.to_csv(RES / "q2_t3_test.csv", index=False, encoding="utf-8-sig")
note(tbl.to_string(index=False))

# ---------------------------------------------------------------- Q2-2 금리 인상기 × 차입금의존도
note("\n- [표] 차입금의존도 3분위별 다음 해 ICR<1 전락률 (금리 인상 전 vs 인상기)")
d = p[p["icr_drop_next"].notna() & p["borrowing_dep"].notna()].copy()
d["period"] = np.where(d["year"].between(2021, 2023), "인상기 (2021~23 → 다음 해)",
                       np.where(d["year"].between(2016, 2020), "인상 전 (2016~20 → 다음 해)", None))
d = d[d["period"].notna()]
d["debt_t"] = d.groupby("year")["borrowing_dep"].transform(lambda s: pd.qcut(s, 3, labels=["하", "중", "상"]))
tab = d.groupby(["period", "debt_t"], observed=True)["icr_drop_next"].mean().unstack(0)
tab = tab[["인상 전 (2016~20 → 다음 해)", "인상기 (2021~23 → 다음 해)"]]
tab.to_csv(RES / "q2_rate_hike_debt.csv", encoding="utf-8-sig")
note((tab * 100).round(1).astype(str).add("%").to_string())

fig, ax = plt.subplots(figsize=(7.2, 3.4))
x = np.arange(3)
for j, (col, c) in enumerate(zip(tab.columns, [GRAY, BLUE])):
    bars = ax.bar(x + (j - 0.5) * 0.36, tab[col].values, width=0.34, color=c, label=col)
    for b, v in zip(bars, tab[col].values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.1%}", ha="center", fontsize=8.5, color=INK)
ax.set_xticks(x, ["차입금의존도 하", "중", "상"])
pct_axis(ax)
ax.grid(axis="x", visible=False)
ax.set_ylabel("다음 해 ICR<1 전락률")
ax.set_title("그림 6. 차입금의존도별 이자 감당 능력 상실률: 금리 인상 전 vs 인상기", loc="left")
ax.legend(loc="upper left", fontsize=9)
save(fig, "fig6_rate_hike_debt.png")

# ---------------------------------------------------------------- Q3 준비: 타깃 구조 점검
note("\n" + "=" * 60)
note("Q3 준비: 예측 타깃 점검")
note("=" * 60)
p = p.sort_values(["stock_code", "year"])
gap = p["year"] - p.groupby("stock_code")["year"].shift(1)
p["b1"] = p.groupby("stock_code")["icr_below1"].shift(1).where(gap == 1)   # 전체 패널에서 직전 연도 값
t = p[p["zombie_entry_next"].notna()].copy()
two = (t["icr_below1"] == 1) & (t["b1"] == 1)
pos = t["zombie_entry_next"] == 1
note(f"- 타깃 표본 {len(t):,}건, 신규 진입 {pos.sum():,}건 ({pos.mean():.1%})")
note(f"- 신규 진입 중 't년과 t-1년이 이미 ICR<1'인 비율: {(two & pos).sum() / pos.sum():.1%} (정의상 100%)")
note(f"- 단순 규칙 '2년 연속 ICR<1이면 다음 해 한계기업' → 정밀도 {(two & pos).sum() / two.sum():.1%}, "
     f"재현율 {(two & pos).sum() / pos.sum():.1%}")
note("  → 현재 타깃은 ICR만 보고도 대부분 맞힐 수 있음. 최종 보고서에서는 ICR 제외 모델과 함께,")
note("    'ICR≥1인 시점에서 3년 안에 한계기업이 되는가' 같은 더 이른 조기경보 타깃을 추가로 검토")

(RES / "summary.txt").write_text("\n".join(summary), encoding="utf-8")
print(f"\n요약 저장: {RES / 'summary.txt'}")
