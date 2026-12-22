# 육지 태양광 출력제어일 예측용 데이터

기존 모델과 같은 예보를 쓰려면 **verified_ecmwf_ifs025.csv**로 시작한다. 봄 학습 표본은 기존 396일에서 664일로 늘었고 양성은 48일에서 73일로 늘었다. 새로 추가한 268일은 모두 학습 구간에 속한다. 데이터는 하루 한 행이고 한국 시간 기준이다.

| 파일 | 기간 | 전체 일수 | 양성 | 사용 목적 |
|---|---|---:|---:|---|
| verified_ecmwf_ifs025.csv | 2024-03-08 ~ 2026-06-30 | 845 | 120 | 공식 실적으로 학습 및 봄 평가 |
| verified_gfs_global.csv | 2024-01-21 ~ 2026-06-30 | 892 | 120 | GFS 예보 비교 |
| curtailment_daily.csv | 2024-03-08 ~ 2026-11-30 | 998 | 151 | 기존 730일의 팀 라벨을 유지한 ECMWF 확장판 |
| curtailment_daily_gfs.csv | 2024-01-21 ~ 2026-11-30 | 1,045 | 151 | 기존 팀 라벨을 유지한 GFS 확장판 |

같은 날짜가 겹치므로 네 파일을 세로로 합치지 않는다. 두 예보를 공정하게 비교하려면 공통 날짜로 제한한다. 학습·검증·시험별 일수와 양성 개수는 splits.csv에 있다.

## 학습 방법

정답은 solar_label이다. 날짜와 정답 근거, 분할 및 할인 정보는 입력에서 제외한다. 아래 예시는 16개 입력 열을 선택한다. 표준화가 필요하면 학습 행에서만 평균과 표준편차를 구한다.

~~~python
import pandas as pd

df = pd.read_csv("verified_ecmwf_ifs025.csv", parse_dates=["date"])
x = df.drop(
    columns=["date", "solar_label", "status", "split_spring", "split_autumn", "is_discount_2026"]
)
y = df["solar_label"]
split = df["split_spring"]
X_train, y_train = x[split == "train"], y[split == "train"]
X_val, y_val = x[split == "val"], y[split == "val"]
X_test, y_test = x[split == "test"], y[split == "test"]
~~~

봄 검증은 2026년 1월 1일~3월 27일, 시험은 4월 18일~5월 31일이다. unused는 제외한다. 공식 실적판에는 가을 시험 기간이 없다. 가을 추정치 비교는 확장판의 split_autumn으로 진행하고 결과에 추정치 사용을 명시한다.

## 라벨 대조

[전력거래소 전국 태양광·풍력 제어횟수](https://www.data.go.kr/data/15132422/fileData.do)의 2024년 말 판과 2026년 9월 판에서 육지 태양광의 2024년 발생일 26일이 일치했다. 이 중 12월 4일은 기존 자료에 들어 있어 앞선 25일만 추가했다. additional_events.csv에 지역과 시간대 원문을 보존했다. 공식 파일의 안내에 따라 대조 범위 내 미기록일은 0으로 두었다. 대상은 당일 태양광 제어 여부이며 특정 시각의 감발량은 알 수 없다.

- 공식 실적판은 kpx_solar 또는 kpx_no_event로 구분한다. 2026년 5월 25일은 전남 풍력만 기록되어 태양광 0으로 반영했다. 이에 따라 봄 시험 양성은 21일에서 20일로 바뀐다.
- 9월 판의 육지 파일명은 26년 상반기이며 최종 발생일은 6월 13일이다. 7~9월의 팀 추정 양성 중 10일이 파일에 없다. 7~11월 153일은 미확인으로 보고 공식 실적판에서 뺐다. label_review.csv에는 9월 말까지 팀 양성과 파일 등재 여부가 다른 11일이 있다. 미등재를 근거로 3분기 추정값을 0으로 변경하지 않았다.
- 확장판은 2024년 12월부터 원래 팀의 estimated_solar 126일, excluded_96mw 46일, no_record 558일을 그대로 쓴다. 미공지일의 실제 제어 여부에는 불확실성이 남는다.

## 수집 및 재현

- [Open-Meteo Previous Runs](https://open-meteo.com/en/docs/previous-runs-api)에서 ECMWF IFS 0.25°와 GFS 48시간 전 예보를 수집했다. [Open-Meteo 데이터 이용 조건](https://open-meteo.com/en/terms) 및 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)에 따라 출처를 표시한다. 나주·해남·군산·서산·청주·안동·진주·원주·수원·서울 10개 지점의 기존 가중 방식을 적용했다. 일사량과 강수량은 구간 시작으로 한 시간 당겼고 음수 강수량은 0으로 처리했다. 2024년 12월 1~2일 09~16시의 140개 지점·시간 조합에서 두 모델 모두 각각 기존 네 기상값과 일치했다. 첫날 이전은 필요한 예보가 불완전해 제외했다.
- [전력거래소 육지 하루전 수요예측](https://www.kpx.or.kr/pssInland.es?mid=a10404090100)의 issue_date를 2023-12-30부터 2024-11-30까지 7일씩 이동해 주간표 49개를 수집했다. 8,232시간을 추가하고 기존 첫 주의 결측 15칸을 다시 계산했다. 대상일 수요는 사용하지 않는다.
- [한국천문연구원 특일 정보](https://www.data.go.kr/data/15012690/openapi.do) 기준 팀 달력과 2024년 로컬 달력을 사용했다. 기존 시도별 태양광 거래량 가중치는 2025년 연간 값으로 고정했다. 이는 2024년 당시 실시간으로 알 수 없던 값이다. 21일의 라벨 공개 지연도 팀의 가정으로, 엄밀한 실시간 운영 검증에는 당시 공개된 가중치와 공지 시각 확인이 필요하다.
- sources 폴더에는 전력거래소 배포 ZIP 두 개, 정리한 시간별 예보·수요와 달력, 기존 팀 전처리 표와 코드가 있다. Python 3.12 이상과 pandas, NumPy 환경에서 python build.py를 실행하면 네 일별 표와 대조표를 다시 만든다. 파일 인코딩은 UTF-8 BOM이다. 기존 팀 자료는 [커밋 3744d4e](https://github.com/Strawbally/hackathon/tree/3744d4efe5924fa640eea79b088f120db91490bb/data/processed)를 기준으로 했다.
