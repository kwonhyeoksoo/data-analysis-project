# 재무제표 기반 한계기업 조기 예측

국내 상장 비금융기업(코스피·코스닥 2,388개, 2015~2025년)의 재무제표로 한계기업 진입을 미리 알아낼 수 있는지 분석하는 프로젝트입니다.

## 제출물

- 1차: [프로젝트 제안서](01_proposal/01_proposal.md)
- 2차: [중간 보고서](02_midterm/02_midterm_report.md)

## 폴더 구조

```
data-analysis-project/
├─ 01_proposal/        1차 제안서
├─ 02_midterm/         중간 보고서
├─ src/                수집·전처리·분석 코드
├─ figures/            보고서 그림
├─ results/            집계 결과표
└─ data/               원천·가공 데이터 (ValueSearch 재배포 제한으로 저장소에 포함하지 않음)
```

## 실행 순서

```
pip install -r requirements.txt
python src/00_test_connection.py      # DART API 연결 확인 (.env에 DART_API_KEY 필요)
python src/01_build_corp_list.py      # 분석 대상 상장사 목록
python src/03_build_dataset.py        # ValueSearch 엑셀 + 기업 목록 → 분석용 패널
python src/04_analysis_q1_q2.py       # Q1·Q2 분석, 그림과 표
```

`02_collect_financials.py`는 DART 재무제표 수집용으로, 현재는 ValueSearch 값 검증에만 사용합니다.
