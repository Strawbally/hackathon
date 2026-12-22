# 전처리 설명서

원본 데이터를 모델 입력용 표 `data/processed/curtailment_daily.csv`로 바꾸는 방법이다. 새 데이터를 추가할 때도 이 형식에 맞춘다.

## 1. 실행

저장소 루트에서 차례로 실행한다.

```powershell
uv sync
```

```powershell
uv run python scripts/build_solar_labels.py
```

```powershell
uv run python scripts/preprocess_curtailment.py
```

```powershell
uv run pytest tests/test_build_solar_labels.py tests/test_preprocess_curtailment.py
```

전처리 결과가 `998일, 날짜 포함 23열`이고 테스트가 모두 통과하면 성공이다. 정답 파일은 이미 저장소에 있으므로, 정답을 바꾸지 않았다면 두 번째 명령은 건너뛰어도 된다.

## 2. 결과 형식

**하루 한 행**이고, `date`는 예측 대상일(할인할지 정하는 날)이다. CSV는 UTF-8 BOM, 날짜는 `YYYY-MM-DD`, 시각은 한국 시간이다.

### 정답과 관리용 열: 모델 입력에 넣지 않는다

| 열 | 내용 |
|---|---|
| `solar_label` | **정답.** 11~14시에 태양광이 제어된 날이면 1 (998일 중 148일) |
| `label_source` | `official`은 전력거래소 발전원별 실적, `estimated`는 공지로 추정한 값(2026년 7월부터) |
| `label_known_date` | 그날의 정답이 공개된 날. 마지막 이틀은 비어 있다 |
| `split_spring`, `split_autumn` | 시즌별 `train` / `val` / `test` / `unused` |
| `is_discount_2026` | 실제 할인일. 주말 규칙과 비교할 때 쓴다 |

### 입력 열

표에는 입력 열이 16개 있고, 대표 모델은 굵게 표시한 8개만 쓴다. 수급 입력 3개는 [따로 계산한다](#수급-입력-3개).

| 묶음 | 열 | 만드는 방법 |
|---|---|---|
| 날씨 | **`radiation_noon`**, **`cloud_noon`**, **`temp_noon`** | 11~14시 평균 일사량(W/m²), 운량(%), 기온(°C) |
| 날씨 | `radiation_day`, **`precip_day`** | 9~16시 평균 일사량, 강수량 합(mm). 음수 강수는 0으로 바꾼다 |
| 날씨 | `radiation_noon_honam` | 전남·전북 지점만의 11~14시 일사량 |
| 달력 | `is_saturday`, **`is_sunday`**, `is_holiday`, **`is_day_off`** | 0 또는 1 |
| 달력 | `day_off_run` | 대상일이 속한 연휴의 길이(일). 평일은 0 |
| 달력 | **`season_sin`**, **`season_cos`** | 1년 주기 |
| 수요 | `demand_noon_lag1`, `demand_noon_lag7`, `demand_noon_mean7` | 1일 전, 7일 전, 직전 7일 평균의 11~14시 수요예측(MW). 첫날부터 계산하도록 7일의 선행 자료를 포함한다 |

### 수급 입력 3개

공용 표에는 넣지 않고 `scripts/solar_balance.py`가 학습할 때 계산한다.

| 열 | 만드는 방법 |
|---|---|
| `solar_capacity_mw` | 두 달 전 월말의 태양광 설비 용량. 자료가 끝난 2026년은 마지막 12개월의 평균 증가량으로 늘려 추정한다 |
| `demand_noon_expected` | 같은 유형(평일 또는 쉬는 날)인 지난 4일의 11~14시 수요예측 평균 |
| `solar_ratio_noon` | 설비 용량 × 일사량 ÷ 1000 ÷ 어림 수요 |

### 원본 파일

| 원본 | 쓰는 값 |
|---|---|
| `data/curtailment/solar_labels.csv` | 정답 ([기준](../data/curtailment/README.md)) |
| `data/weather/previous_runs_strict_*.zip` | 48시간 전 예보(`*_d2`) |
| `data/generation/solar_sido_weights.csv` | 지점 가중치(`weight_year`) |
| `data/calendar/calendar_2024_mar_nov.csv`, `calendar.csv` | 요일, 공휴일, 실제 할인일 |
| `data/market/demand_forecast_*.csv` | 지난 날의 수요예측 |

### 2024년 추가 구간

2024-03-08부터 11-30까지 268일을 추가했다. 이 구간에 11~14시 태양광 출력제어일이 25일 있다. 12월 이후와 같은 방식으로 전처리한다.

- [ECMWF 예보](../data/weather/previous_runs_strict_2024.csv.zip)는 [Open-Meteo Previous Runs](https://open-meteo.com/en/docs/previous-runs-api)의 `ecmwf_ifs025` 48시간 전 예보다. 기존 [10개 지점](../data/weather/README.md)에서 일사량까지 갖춰진 3월 8일부터 매일 09~16시 7개 구간을 사용한다(18,760행). 일사량과 강수량은 API 시각을 한 시간 당겨 구간 시작에 맞췄다. [Open-Meteo 제공, CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [달력](../data/calendar/calendar_2024_mar_nov.csv)은 [2024년 달력](../data/calendar/calendar_2024.csv)에서 해당 기간만 추렸다. 2024년에는 `is_discount_2026`을 0으로 둔다.
- [수요예측](../data/market/demand_forecast_2024.csv)은 [전력거래소 육지 하루전 발전계획용 수요예측](https://www.kpx.or.kr/pssInland.es?mid=a10404090100) 주간표의 2023-12-24 ~ 2024-11-30이다(8,232시간, MW). 1h를 00시로 맞췄고 3월 7일까지는 과거 수요 계산에만 쓴다.

기존 지역 가중치에는 2025년 연간 거래량이 쓰인다. 2024년에도 동일한 가중치를 적용한 사후 실험이다. 당시 운영을 재현할 때는 해당 시점에 공개된 가중치를 별도로 확인해야 한다. 2024년 추가 구간의 `label_known_date`는 [정답 생성 규칙](../data/curtailment/README.md)에 따라 2024-12-06으로 둔다.

## 3. 꼭 지킬 규칙

1. **전날 18시에 이미 공개된 값만 입력에 쓴다.** 공개 시각이 확인되지 않으면 넣지 않는다.

   | 데이터 | 입력 가능 여부 |
   |---|---|
   | 48시간 전 예보 `*_d2` | 가능 |
   | 하루 전 예보 `*_d1` | 불가. 전날 18시 뒤에 나온 예보가 일부 섞여 있다 |
   | 최신 예보 `*_d0` | 불가 |
   | 대상일 당일의 수요예측, SMP | 불가. 전날 18시 전 공개가 확인되지 않았다 |
   | 전날까지의 수요예측 | 가능 |
   | 출력제어 실적(전날 것 포함) | 불가. 공개까지 2~80일 걸린다 |

2. **시각은 구간 시작 기준이다.** `11`은 11~12시다. 할인 시간 11~14시는 `11, 12, 13` 세 값의 평균이다.
3. **지점별 값은 태양광 비중으로 가중 평균한다.** 제주는 뺀다. 예보 지점이 없는 광역시는 가까운 도에 합친다(예: 광주 → 전남). 같은 시도에 지점이 둘이면 비중을 반씩 나눈다.
4. **표준화는 전처리에서 하지 않는다.** 모델 코드에서 학습 구간만으로 평균과 표준편차를 구해 적용한다.
5. **결측을 임의로 채우지 않는다.** 비어 있는 이유를 확인하고 문서에 적는다.
6. **분할은 시간순이다.** 시험 시작 전에 정답이 공개된 날만 `train`과 `val`에 넣는다. 대표 모델은 `test` 날짜만 쓰고, 학습은 날마다 그때까지 공개된 정답으로 다시 한다.

   | 시즌 | train | val | test |
   |---|---|---|---|
   | 봄 | 2025-12-31까지 | 2026-01-01 ~ 03-19 | 2026-04-18 ~ 05-31 |
   | 가을 | 2026-04-17까지 | 2026-04-18 ~ 07-12 | 2026-09-05 ~ 10-31 |

   `test`는 최종 채점에만 쓴다. 설정은 `val`에서 고른다.

## 4. 새 입력 데이터 추가

예: 시간별 풍속 예보 `data/wind/wind_d2.csv`(열: `time`, `wind_d2`)를 추가하는 경우.

1. 원본을 `data/<이름>/`에 넣고 `README.md`에 출처, 단위, 시각 기준, **공개 시각**을 적는다.
2. `scripts/preprocess_curtailment.py`에 함수를 하나 만든다. `date`를 인덱스로 하는 하루 한 행 표를 돌려주면 된다.

   ```python
   def wind_features(wind: pd.DataFrame) -> pd.DataFrame:
       noon = daily_mean(wind.set_index("time")[["wind_d2"]], DISCOUNT_HOURS)
       return noon.rename(columns={"wind_d2": "wind_noon"})
   ```

3. `build()`에서 읽어 `parts`에 더한다.

   ```python
   parts.append(wind_features(read_csv(DATA / "wind" / "wind_d2.csv", "time")))
   ```

4. 이 문서의 입력 열 표에 새 열을 추가한다. 모델 코드에도 새 열을 입력 묶음으로 등록한다.
5. 1절의 명령을 다시 실행한다. 날씨·달력처럼 비면 안 되는 열에 결측이 있으면 오류가 난다.

열 이름은 `무엇_언제` 형식의 영어 소문자로 짓는다(예: `wind_noon`, `demand_noon_lag1`). 지난 값에는 `_lag일수`를 붙인다.

## 5. 기간 늘리기

`scripts/preprocess_curtailment.py` 위쪽의 목록에 파일을 추가하면 이어 붙는다. **달력에 있는 날이 표의 기간**이 된다.

```python
CALENDAR_FILES = [
    DATA / "calendar" / "calendar_2024_mar_nov.csv",
    DATA / "calendar" / "calendar.csv",
]
```

| 목록 | 필요한 열 | 주의할 점 |
|---|---|---|
| `CALENDAR_FILES` | `date`, `weekday`, `is_weekend`, `is_holiday`, `is_discount_2026` | 할인이 없던 해는 `is_discount_2026`을 0으로 채운다 |
| `WEATHER_FILES` | `time`, `site`, `sido`, `radiation_d2`, `cloud_d2`, `temp_d2`, `precip_d2` | 10개 지점의 9~15시가 모두 있어야 한다 |
| `DEMAND_FILES` | `time`, `demand_forecast_mw` | 달력의 첫날보다 7일 앞부터 넣는다. 수요 입력에 결측이 있으면 전처리가 중단된다 |

기존 파일과 날짜가 겹치면 오류가 난다. 겹치는 구간은 새 파일에서 뺀다. 정답은 2024-01-01부터 2026-11-30까지 이미 있다. 일수를 확인하는 테스트의 숫자는 새 값으로 고친다.

### 새 출력제어 공지

1. `data/market/curtailment_days.csv`에 날짜와 공지 주소를 추가한다.
2. 공지와 이미지를 받는다. 이미지는 `data/raw/market/notices/`(Git 제외)에 저장된다.

   ```powershell
   uv run python scripts/collect/fetch_curtailment_notices.py
   ```

3. 이미지 표를 보고 `data/curtailment/capacity_transcript.txt`에 한 줄을 추가한다. 형식은 `날짜 시작시각 용량/배전망연계분 ...`이다.

   ```text
   2026-05-17 10 96 1048 1817/465 96 96 96 96
   ```

   10~11시 96MW, 11~12시 1,048MW, 12~13시 1,817MW(배전망 연계분 465MW) 순서다. 표에 값이 없는 시간은 `.`으로 적는다.
4. `scripts/build_solar_labels.py`의 `LAST_DAY`를 마지막으로 확인한 날로 바꾼다.

## 6. 올리기 전 확인

- [ ] 하루 한 행이고 날짜가 겹치지 않는다.
- [ ] 새 열의 공개 시각이 전날 18시보다 이르다는 근거를 적었다.
- [ ] 정답과 관리용 열이 모델 입력에 들어가지 않는다.
- [ ] 테스트가 모두 통과한다.
- [ ] 바꾼 파일만 `git add` 했다.

AI 도구에 맡길 때는 이렇게 요청하면 된다.

> `docs/preprocessing-guide.md`의 2~4절을 지켜서 `data/<이름>/`의 데이터를 `scripts/preprocess_curtailment.py`에 추가해 줘. 전날 18시에 공개된 값인지 먼저 확인하고, 확인되지 않으면 넣지 말고 알려 줘.
