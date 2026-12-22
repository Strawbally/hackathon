# 데이터

모두 공개 데이터이며, 재현에 필요한 파일은 저장소에 들어 있다. 원본은 고치지 않고 가공한 결과를 따로 저장한다.

| 파일 | 내용 | 출처 | 쓰는 곳 |
|---|---|---|---|
| `processed/curtailment_daily.csv` | **모델 학습표.** 하루 한 행, 998일 | 아래 자료를 `preprocess_curtailment.py`로 합침 | 학습, 평가 |
| `curtailment/` | **정답.** 공지 172건의 제어 용량과 최종 정답 | [전력거래소 출력제어 게시판](https://www.kpx.or.kr/board.es?mid=a10109050000&bid=0216) | 정답 |
| `market/solar_audit/` | 발전원별 공식 출력제어 실적 | [공공데이터포털 15132422](https://www.data.go.kr/data/15132422/fileData.do) | 정답 |
| `weather/` | 10개 지점의 48시간 전 예보 | [Open-Meteo Previous Runs](https://open-meteo.com/en/docs/previous-runs-api) (ECMWF, CC BY 4.0) | 날씨 입력 |
| `calendar/` | 공휴일과 실제 할인일 | [한국천문연구원 특일 정보](https://www.data.go.kr/data/15012690/openapi.do) | 달력 입력 |
| `market/demand_forecast_*.csv` | 육지 하루 전 수요예측 | [전력거래소](https://www.kpx.or.kr/pssInland.es?mid=a10404090100) | 수급 입력 |
| `한국전력거래소_연료원별 … _20241231(신재생).csv`, `…_20251231.zip` | 연료원별 설비 용량 | [공공데이터포털 15127395](https://www.data.go.kr/data/15127395/fileData.do) | 태양광 설비 용량 |
| `generation/solar_sido_weights.csv` | 시도별 태양광 비중 | [공공데이터포털 15160189](https://www.data.go.kr/data/15160189/fileData.do) | 예보 가중평균 |
| `한국전력거래소_1분단위 … _20260805.zip` | 발전원별 1분 발전량 | [공공데이터포털 15179196](https://www.data.go.kr/data/15179196/fileData.do) | 탄소 비교(봄) |
| `generation/generation_hourly_*.csv` | 발전원별 시간 발전량 | [공공데이터포털 15106744](https://www.data.go.kr/data/15106744/openapi.do) | 탄소 비교(가을) |
| `reference/` | 배출계수, 충전 할인 조사 | IPCC AR5 등 | 탄소 비교 |

자세한 열 설명과 주의할 점은 각 폴더의 `README.md`에 있다.

## 형식

- 정리한 CSV는 UTF-8 BOM(`encoding="utf-8-sig"`)이다. 2024년 연료원별 원본만 CP949다.
- 시각은 한국 시간, 구간 시작 기준이다. `11:00`은 11~12시다.
- ZIP은 풀지 않아도 코드가 바로 읽는다.

## 원본 다시 받기

재현에는 필요 없다. 새 기간을 받을 때만 `scripts/collect/`의 코드를 쓴다. 받은 원본은 Git에서 제외된 `data/raw/`에 저장된다.

| 코드 | 받는 것 | API 키 (`.env`) |
|---|---|---|
| `fetch_weather.py --strict` | 48시간 전 예보 | 없음 |
| `fetch_market.py` | 수요예측, 출력제어 공지 목록 | 없음 |
| `fetch_curtailment_notices.py` | 공지 본문과 용량표 이미지 | 없음 |
| `solar_sido_weights.py` | 시도별 태양광 비중 (원본 ZIP은 직접 받음) | 없음 |
| `fetch_kpx_generation.py` | 발전원별 시간 발전량 | `KPX_API_KEY` |
| `build_calendar.py` | 공휴일 달력 | `HOLIDAY_API_KEY` |
