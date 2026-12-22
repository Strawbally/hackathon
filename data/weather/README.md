# 날씨 예보

10개 지점의 **48시간 전 예보**다. 전날 18시에 확실히 공개된 값만 쓰려고 하루 전 예보 대신 골랐다.

| 파일 | 기간 | 행 |
|---|---|---:|
| `previous_runs_strict_2024.csv.zip` | 2024-03-08 ~ 2024-11-30, 09~15시만 | 18,760 |
| `previous_runs_strict_hourly.zip` | 2024-12-01 ~ 2026-11-30, 24시간 | 175,200 |

- **출처:** [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api), ECMWF IFS 0.25°(`ecmwf_ifs025`). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). 2026-12-21~22에 받았다.
- 2024-03-08 이전은 일사량 예보가 없어 쓰지 않았다.
- 비어 있는 2026-04-17 ~ 04-23은 72·96시간 전 예보로 채웠다.

## 열

| 열 | 단위 | 내용 |
|---|---|---|
| `time` | | 한국 시간, 구간 시작 기준 |
| `site`, `sido` | | 지점과 시도 |
| `radiation_d2` | W/m² | 일사량 (1시간 평균) |
| `cloud_d2` | % | 운량 (순간값) |
| `temp_d2` | °C | 2m 기온 (순간값) |
| `precip_d2` | mm | 강수량 (1시간 합) |

Open-Meteo의 일사량과 강수량은 '그 시각까지 1시간' 값이라 1시간 당겨 저장했다.

지점은 전남 나주·해남, 전북 군산, 충남 서산, 충북 청주, 경북 안동, 경남 진주, 강원 원주, 경기 수원, 서울이다. 좌표는 `scripts/collect/fetch_weather.py`에 있다.

## 하루 전 예보를 쓰지 않은 이유

Open-Meteo의 하루 전 예보(`_previous_day1`)를 실행 시각별 자료와 대조했다. 13~14시 값에는 전날 15시에 시작한 실행이 섞여 있고, 이 실행은 전날 18시보다 늦은 23시 30분쯤 공개된다. 그대로 쓰면 결정할 때 없던 정보가 들어간다.

## 다시 받기

```powershell
uv run python scripts/collect/fetch_weather.py --strict
```

2024-12-01 이후 파일을 만든다. 2024년 3~11월은 같은 API에서 따로 받아 정리한 파일이다.

## 한계

실제 관측이 아니라 예보다. 약 25km 격자 값이라 지점 좌표와 격자 중심이 조금 다르다.
