"""3단계: 재무제표 수집 (단일회사 전체 재무제표, 사업보고서).

실행: python src/02_collect_financials.py
     python src/02_collect_financials.py --years 2023 2024 2025   (특정 연도만)
     python src/02_collect_financials.py --max-calls 5000          (호출 수 제한)

- 대상: data/processed/corp_list.csv 의 기업 × 2015~2025 사업연도
- 연결(CFS)을 먼저 요청하고, 없으면 별도(OFS)로 다시 요청
- 받는 대로 data/raw/fs/fs_<연도>.csv 에 추가 저장 (자본변동표는 제외)
- 진행 기록은 data/raw/fs/progress.csv → 다시 실행하면 받은 것은 건너뜀
- 일일 한도(20,000건)에 걸리면 저장하고 멈춤 → 다음 날 같은 명령으로 이어받기
"""
import argparse
import time
from datetime import datetime

import pandas as pd

from dart_common import PROC_DIR, RAW_DIR, DartLimitExceeded, call_api, get_key

FS_DIR = RAW_DIR / "fs"
FS_DIR.mkdir(parents=True, exist_ok=True)
PROGRESS_PATH = FS_DIR / "progress.csv"

KEEP_SJ = {"BS", "IS", "CIS", "CF"}  # 재무상태표, 손익계산서, 포괄손익계산서, 현금흐름표
COLS = [
    "corp_code", "bsns_year", "fs_div", "sj_div", "account_id", "account_nm",
    "account_detail", "thstrm_amount", "frmtrm_amount", "currency", "rcept_no",
]
PROGRESS_COLS = ["corp_code", "year", "fs_div", "status", "n_rows", "fetched_at"]


def load_done() -> set:
    """이미 끝난 (기업, 연도). 정상(000)이거나 연결·별도 모두 없음(013)이면 완료로 본다."""
    if not PROGRESS_PATH.exists():
        return set()
    p = pd.read_csv(PROGRESS_PATH, dtype=str)
    p = p[p["status"].isin(["000", "013"])]
    return set(zip(p["corp_code"], p["year"]))


def log_progress(row: dict):
    pd.DataFrame([row])[PROGRESS_COLS].to_csv(
        PROGRESS_PATH, mode="a", header=not PROGRESS_PATH.exists(), index=False, encoding="utf-8"
    )


def fetch_one(key: str, corp_code: str, year: int):
    """한 기업-연도 수집. (사용한 fs_div, 상태코드, 행 목록, 호출 수) 반환."""
    calls = 0
    last_status = None
    for fs_div in ("CFS", "OFS"):
        data = call_api(
            "fnlttSinglAcntAll.json",
            {"corp_code": corp_code, "bsns_year": str(year), "reprt_code": "11011", "fs_div": fs_div},
            key,
        )
        calls += 1
        last_status = data.get("status")
        if last_status == "000":
            return fs_div, "000", data.get("list", []), calls
        if last_status != "013":  # 013(데이터 없음)이 아닌 다른 오류면 별도 재시도 안 함
            break
    return "NONE", last_status, [], calls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int, default=list(range(2015, 2026)))
    ap.add_argument("--max-calls", type=int, default=None, help="이번 실행에서 쓸 최대 호출 수")
    args = ap.parse_args()

    key = get_key()
    corps = pd.read_csv(PROC_DIR / "corp_list.csv", dtype=str)["corp_code"].tolist()
    done = load_done()
    todo = [(c, y) for y in args.years for c in corps if (c, str(y)) not in done]
    print(f"대상 {len(corps):,}개 기업 × {len(args.years)}개 연도 = {len(corps) * len(args.years):,}건")
    print(f"이미 완료 {len(corps) * len(args.years) - len(todo):,}건, 남은 {len(todo):,}건\n")

    calls, n_ok, n_none = 0, 0, 0
    start = time.time()
    try:
        for i, (corp_code, year) in enumerate(todo, 1):
            if args.max_calls and calls >= args.max_calls:
                print(f"\n--max-calls {args.max_calls} 도달, 멈춥니다.")
                break

            fs_div, status, rows, used = fetch_one(key, corp_code, year)
            calls += used

            n_rows = 0
            if rows:
                df = pd.DataFrame(rows)
                df = df[df["sj_div"].isin(KEEP_SJ)].copy()
                df["corp_code"] = corp_code
                df["bsns_year"] = str(year)
                df["fs_div"] = fs_div
                out = FS_DIR / f"fs_{year}.csv"
                df.reindex(columns=COLS).to_csv(
                    out, mode="a", header=not out.exists(), index=False, encoding="utf-8"
                )
                n_rows = len(df)
                n_ok += 1
            else:
                n_none += 1

            log_progress({
                "corp_code": corp_code, "year": year, "fs_div": fs_div, "status": status,
                "n_rows": n_rows, "fetched_at": datetime.now().isoformat(timespec="seconds"),
            })

            if i % 100 == 0:
                rate = calls / max(time.time() - start, 1) * 60
                print(f"  {i:,}/{len(todo):,}건 처리 · 호출 {calls:,}회 · 분당 {rate:.0f}회 · "
                      f"수집 {n_ok:,} / 없음 {n_none:,}")

    except DartLimitExceeded as e:
        print(f"\n일일 호출 한도 초과({e}). 지금까지 받은 것은 저장됐습니다.")
        print("내일 같은 명령을 다시 실행하면 이어서 받습니다.")
    except KeyboardInterrupt:
        print("\n사용자가 중단했습니다. 다시 실행하면 이어서 받습니다.")

    print(f"\n이번 실행: 호출 {calls:,}회, 수집 {n_ok:,}건, 데이터 없음 {n_none:,}건")
    remaining = len(todo) - (n_ok + n_none)
    print(f"남은 기업-연도: {max(remaining, 0):,}건")


if __name__ == "__main__":
    main()
