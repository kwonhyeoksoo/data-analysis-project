"""OpenDART 호출에 공통으로 쓰는 설정과 함수.

다른 스크립트에서 `from dart_common import ...` 로 불러 씁니다.
"""
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

# 폴더 구조: data-analysis-project/src/이 파일 → ROOT = data-analysis-project/
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://opendart.fss.or.kr/api/"

# OpenDART 응답 코드 중 "더 진행하면 안 되는" 것들
FATAL_STATUS = {
    "010": "등록되지 않은 인증키",
    "011": "사용할 수 없는 인증키",
    "012": "접근할 수 없는 IP",
    "101": "부적절한 접근",
    "800": "시스템 점검 중",
    "901": "계정 개인정보 보유기간 만료",
}


class DartLimitExceeded(Exception):
    """일일 호출 한도(020) 초과. 그날은 더 받을 수 없음."""


def get_key() -> str:
    """프로젝트 폴더의 .env 파일에서 DART_API_KEY를 읽는다."""
    load_dotenv(ROOT / ".env")
    key = (os.getenv("DART_API_KEY") or "").strip()
    if not key:
        raise SystemExit(
            f".env 파일에 DART_API_KEY가 없습니다. {ROOT / '.env'} 파일을 만들고\n"
            "DART_API_KEY=발급받은키  한 줄을 적어 주세요."
        )
    return key


def call_api(endpoint: str, params: dict, key: str, retries: int = 3, pause: float = 0.15) -> dict:
    """OpenDART JSON API를 호출하고 응답(dict)을 돌려준다.

    - 네트워크 오류는 최대 `retries`번 재시도
    - 한도 초과(020)는 DartLimitExceeded 예외
    - 키 오류 등 치명적 오류는 즉시 종료
    - 그 외 상태("000" 정상, "013" 데이터 없음 등)는 호출한 쪽에서 판단
    """
    data = None
    for attempt in range(retries):
        try:
            r = requests.get(BASE_URL + endpoint, params={"crtfc_key": key, **params}, timeout=30)
            r.raise_for_status()
            data = r.json()
            break
        except (requests.RequestException, ValueError) as e:
            if attempt == retries - 1:
                raise RuntimeError(f"{endpoint} 호출 실패 ({params}): {e}") from e
            time.sleep(2 * (attempt + 1))

    time.sleep(pause)  # 서버에 부담 주지 않도록 약간 쉼

    status = data.get("status")
    if status == "020":
        raise DartLimitExceeded(data.get("message", "요청 제한 초과"))
    if status in FATAL_STATUS:
        raise SystemExit(f"OpenDART 오류 {status} ({FATAL_STATUS[status]}): {data.get('message')}")
    return data
