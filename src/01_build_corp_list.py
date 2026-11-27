"""2단계: 분석 대상 상장사 목록 만들기.

실행: python src/01_build_corp_list.py

1) DART 전체 고유번호 목록(corpCode.xml)을 받고 종목코드가 있는(상장) 회사만 남김
2) 회사마다 기업개황(company.json)을 조회해 시장·업종·결산월을 확인
   → 약 2,700건 호출. 중간에 끊겨도 다시 실행하면 이어서 조회
3) 코스피·코스닥 / 12월 결산 / 금융·보험업 제외 / 스팩 제외 조건으로 필터링

결과: data/processed/corp_list.csv
"""
import io
import zipfile
import xml.etree.ElementTree as ET

import pandas as pd
import requests

from dart_common import BASE_URL, PROC_DIR, RAW_DIR, DartLimitExceeded, call_api, get_key

CORP_CODES_PATH = RAW_DIR / "corp_codes.csv"
COMPANY_INFO_PATH = RAW_DIR / "company_info.csv"
OUT_PATH = PROC_DIR / "corp_list.csv"

INFO_COLS = ["corp_code", "corp_name", "stock_code", "corp_cls", "induty_code", "acc_mt", "est_dt", "status"]
MARKET = {"Y": "KOSPI", "K": "KOSDAQ"}


def download_corp_codes(key: str) -> pd.DataFrame:
    """corpCode.xml(zip) → DataFrame. 한 번 받으면 파일로 저장해 재사용."""
    if CORP_CODES_PATH.exists():
        return pd.read_csv(CORP_CODES_PATH, dtype=str).fillna("")
    r = requests.get(BASE_URL + "corpCode.xml", params={"crtfc_key": key}, timeout=120)
    r.raise_for_status()
    try:
        z = zipfile.ZipFile(io.BytesIO(r.content))
    except zipfile.BadZipFile:
        raise SystemExit(f"고유번호 목록 다운로드 실패: {r.text[:300]}")
    root = ET.fromstring(z.read(z.namelist()[0]))
    rows = [
        {
            "corp_code": e.findtext("corp_code", "").strip(),
            "corp_name": e.findtext("corp_name", "").strip(),
            "stock_code": e.findtext("stock_code", "").strip(),
            "modify_date": e.findtext("modify_date", "").strip(),
        }
        for e in root.iter("list")
    ]
    df = pd.DataFrame(rows)
    df.to_csv(CORP_CODES_PATH, index=False, encoding="utf-8")
    return df


def fetch_company_info(key: str, corp_codes: list[str]) -> pd.DataFrame:
    """기업개황 조회. 이미 받은 회사는 건너뛰고, 받는 대로 파일에 추가 저장."""
    done = set()
    if COMPANY_INFO_PATH.exists():
        done = set(pd.read_csv(COMPANY_INFO_PATH, dtype=str)["corp_code"])
    todo = [c for c in corp_codes if c not in done]
    print(f"기업개황: 전체 {len(corp_codes)}개 중 남은 {len(todo)}개 조회")

    for i, code in enumerate(todo, 1):
        data = call_api("company.json", {"corp_code": code}, key)
        row = {c: data.get(c, "") for c in INFO_COLS}
        row["corp_code"] = code
        pd.DataFrame([row])[INFO_COLS].to_csv(
            COMPANY_INFO_PATH, mode="a", header=not COMPANY_INFO_PATH.exists(), index=False, encoding="utf-8"
        )
        if i % 200 == 0:
            print(f"  {i}/{len(todo)}")
    return pd.read_csv(COMPANY_INFO_PATH, dtype=str).fillna("")


def main():
    key = get_key()
    codes = download_corp_codes(key)
    listed = codes[codes["stock_code"] != ""]
    print(f"DART 등록 회사 {len(codes):,}개 중 종목코드 있는 회사 {len(listed):,}개")

    try:
        info = fetch_company_info(key, listed["corp_code"].tolist())
    except DartLimitExceeded:
        raise SystemExit("오늘 API 한도를 다 썼습니다. 내일 다시 실행하면 이어서 조회합니다.")

    info = info[info["status"] == "000"].copy()
    steps = [("기업개황 조회 성공", len(info))]

    info = info[info["corp_cls"].isin(MARKET)]
    steps.append(("코스피·코스닥", len(info)))

    info = info[info["acc_mt"].str.zfill(2) == "12"]
    steps.append(("12월 결산", len(info)))

    # KSIC 64~66 = 금융 및 보험업 (은행·보험·증권·지주회사 등)
    info = info[~info["induty_code"].str[:2].isin(["64", "65", "66"])]
    steps.append(("금융·보험업 제외", len(info)))

    info = info[~info["corp_name"].str.contains("스팩|기업인수목적", na=False)]
    steps.append(("스팩 제외", len(info)))

    info["market"] = info["corp_cls"].map(MARKET)
    info["industry_2digit"] = info["induty_code"].str[:2]
    out = info[["corp_code", "stock_code", "corp_name", "market", "induty_code", "industry_2digit", "est_dt"]]
    out.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")

    print("\n[필터링 단계별 기업 수]  ← 보고서 '데이터 구성'에 그대로 쓰면 됩니다")
    for name, n in steps:
        print(f"  {name:<16} {n:>6,}개")
    print(f"\n저장: {OUT_PATH}")
    print(f"시장별: {out['market'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
