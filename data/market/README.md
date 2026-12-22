# 육지 전력시장 자료

전력거래소의 공개 화면에서 받았고 제주는 뺐다.

| 파일 | 열과 단위 | 기간 |
|---|---|---|
| [demand_forecast_2024.csv](demand_forecast_2024.csv) | `time`, `demand_forecast_mw` 육지 하루 전 수요예측(MW) | 2023-12-24 ~ 2024-11-30, 8,232시간 |
| [demand_forecast_hourly.csv](demand_forecast_hourly.csv) | 위와 같음 | 2024-12-01 ~ 2026-11-30, 17,520시간 |
| [curtailment_days.csv](curtailment_days.csv) | `date` 시행일, `region`, `note` 제어 사유, `source_url` 공지 | 2024-12 ~ 2026-11, 172일 |
| [solar_audit/](solar_audit/README.md) | 발전원별 공식 출력제어 실적과 태양광 설비 용량 | 2024-01 ~ 2026-06 |

- `time`은 한국 시간, 구간 시작 기준이다. 전력거래소의 1h는 00:00이다. 중복과 결측은 없다.
- `curtailment_days.csv`에는 발전원 구분이 없다. 태양광 제어일의 정답은 [data/curtailment](../curtailment/README.md)에 있다.
- 대상일 당일의 수요예측은 전날 18시 전에 공개됐는지 확인되지 않아 입력에 쓰지 않는다. 지난 날의 값만 쓴다.
- 공공데이터포털 [15131225](https://www.data.go.kr/data/15131225/openapi.do)의 2026-09-05 수요예측 24시간과 모두 같은 것을 확인했다.

## 다시 받기

```powershell
uv run python scripts/collect/fetch_market.py
```

2024-12-01부터의 수요예측과 공지 목록을 받는다. 받은 화면은 Git에서 제외된 `data/raw/market/`에 저장해 다시 쓴다. 이미지로만 올라온 새 공지는 직접 확인해야 한다.
