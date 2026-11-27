"""1단계: API 연결 확인 + 이자비용이 어떤 계정으로 들어오는지 보기.

실행: python src/00_test_connection.py
삼성전자(고유번호 00126380) 2024 사업보고서 연결재무제표를 받아서
주요 계정과 '이자'·'금융원가'가 들어간 계정을 출력합니다.
API 호출 1건만 씁니다.
"""
import pandas as pd

from dart_common import call_api, get_key

key = get_key()
data = call_api(
    "fnlttSinglAcntAll.json",
    {"corp_code": "00126380", "bsns_year": "2024", "reprt_code": "11011", "fs_div": "CFS"},
    key,
)
print("응답 상태:", data.get("status"), data.get("message"))
if data.get("status") != "000":
    raise SystemExit("데이터를 받지 못했습니다. 위 메시지를 확인하세요.")

df = pd.DataFrame(data["list"])
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 40)
cols = ["sj_div", "account_id", "account_nm", "thstrm_amount"]

print(f"\n받은 행 수: {len(df)}  (재무제표 구분별: {df['sj_div'].value_counts().to_dict()})")

print("\n[주요 계정]")
main_ids = [
    "ifrs-full_Revenue", "dart_OperatingIncomeLoss", "ifrs-full_ProfitLoss",
    "ifrs-full_Assets", "ifrs-full_Liabilities", "ifrs-full_Equity",
    "ifrs-full_CashFlowsFromUsedInOperatingActivities",
]
print(df[df["account_id"].isin(main_ids)][cols].to_string(index=False))

print("\n[이자 / 금융원가 관련 계정]  ← 이자비용을 어디서 가져올지 판단용")
mask = df["account_nm"].str.contains("이자|금융원가|금융비용", na=False)
print(df[mask][cols].to_string(index=False))
