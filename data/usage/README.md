# data/usage

`sido_electricity_sales.csv`: 2024년 시도별 전력 판매량(MWh). 주거용, 업무용(공공+서비스업), 산업용(농림어업·광업 포함), 합계.

- 출처: 전력통계정보시스템 EPSIS, [시도별 용도별 판매전력량](https://epsis.kpx.or.kr/epsisnew/selectEksaAscAsaChart.do?menuId=060405) (한국전력통계). 2026-12-22에 2024년 표의 값을 옮겼다. 값이 0인 '개성' 행은 뺐다.
- 2025년이 아니라 2024년을 쓰는 이유: 2025년은 학습·검증 기간이고, 그해 통계는 다음 해 7월쯤 갱신되므로 당시에는 알 수 없다. 사이트의 기본 선택은 2025년이라 받을 때 표의 연도를 바꿔야 한다.
- 기온 가중 실험(`scripts/mlp_extra_inputs.py --usage`)에 쓴다. 아래 기온 파일과 함께 읽는다.

`sido_temperature_d2_daily.csv`: 17개 시도의 일평균 기온 예보(°C), 2024-12-01 ~ 2026-11-30, 결측 없음.

- 출처: [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api), ECMWF IFS 0.25°, 48시간 전 예보(비면 72·96시간 전).
- 10개 지점은 `data/weather/previous_runs_strict_hourly.zip`의 값을 쓰고, 빠진 8개 시도(인천·부산·대구·대전·광주·울산·세종·제주)만 새로 받았다. 전남은 두 지점의 평균이다.
- 다시 만들기: `uv run python scripts/fetch_sido_temperature.py`
