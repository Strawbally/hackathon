# 데이터 수집 명세서 (역할 분담)

주제: **날씨 예보로 전기차 낮 충전 할인일을 고르는 AI**

마감: **12/22(화) 12:00까지 각자 PR 병합.** 13:00 멘토링과 17:00 중간점검 전에 모델에 넣어야 합니다.

## 1. 지금 있는 것과 부족한 것

main에 이미 있는 데이터:

| 데이터 | 기간 | 상태 |
|---|---|---|
| 1분 단위 발전원별 발전량 (PPA·BTM 태양광 포함) | 2024-12-01 ~ 2026-08-05 | 있음. 정답값(낮 충전 감축률) 계산에 씀 |
| `data/open_meteo_forecast_hourly.csv` (5개 지점) | 2024-12-01 ~ 2026-08-05 | 있음. 다만 Historical Forecast API는 매 예보의 첫 몇 시간을 이어 붙인 값이라 실제 '전날 예보'보다 정확함 → **성능이 부풀려질 수 있음** |
| `ev-pilot/` (@wooo-siiik, #12) | 2024-12 ~ 2026-08 | 독립 재분석. Open-Meteo Previous Runs **GFS** 24시간 전 예보(4개 지역)와 MLP로 2026년 봄 할인 17일을 다시 고름. 전날 예보와 딥러닝은 여기서 일부 해결됨 |
| 연료원별 거래량(2023·2024·2025), 총발전량(2017~2021) | | 이 주제에는 거의 안 씀 |

부족한 것을 4명이 나눠 받습니다.

1. 진짜 전날 예보 (누수 제거), 지점 확대, 2026년 가을까지 연장 → **A**
2. 2026-08-06 이후 발전량 (실제 가을 할인 9/5~10/31을 시험 구간으로 쓰기 위해), 시도별 태양광 비중 (날씨 지점 가중치) → **B**
3. SMP·하루 전 수요예측·출력제어 일자 (낮에 전기가 남는 날인지 보여 주는 신호) → **C**
4. 공휴일·실제 할인일 달력, 공식 배출계수, 소비자 반응 근거 → **D**

## 2. 담당과 소유 파일 (충돌 방지의 핵심)

**각자 아래 표의 자기 파일·폴더만 만들고 고칩니다.** 서로 다른 파일만 고치면 PR끼리 충돌이 나지 않습니다.

| 역할 | 담당 | 이슈 | 만들거나 고칠 수 있는 파일 |
|---|---|---|---|
| A 날씨 예보 | @qweasd242912-ctrl | #8 | `scripts/fetch_weather.py`, `data/weather/` |
| B 발전량·시도별 태양광 | @Strawbally | #9 | `scripts/fetch_kpx_generation.py`, `scripts/solar_sido_weights.py`, `data/generation/` |
| C 전력시장 신호 | @wooo-siiik | #10 | `scripts/fetch_market.py`, `data/market/` |
| D 달력·참고값 | @231-r | #11 | `scripts/build_calendar.py`, `data/calendar/`, `data/reference/` |

담당을 서로 바꾸고 싶으면 이슈의 Assignees만 바꾸세요. 이 표는 고치지 않아도 됩니다.

### 건드리지 않는 공용 파일

- `pyproject.toml`, `uv.lock`, `.env.example`, `.gitignore`
- `README.md`, `AGENTS.md`, `.github/`, `docs/`
- `data/README.md`: 네 폴더 안내는 이미 넣어 두었습니다. 설명은 **자기 폴더의 `README.md`** 에만 씁니다.
- 기존 스크립트(`scripts/carbon_intensity.py`, `scripts/discount_day_forecast.py`), `results/`
- `data/` 바로 아래의 기존 파일. 특히 `data/open_meteo_forecast_hourly.csv`는 지금 모델이 쓰므로 지우거나 덮어쓰지 않습니다.
- 다른 사람의 폴더 (예: `ev-pilot/`는 @wooo-siiik의 독립 분석)

새 패키지는 설치하지 않습니다. 표준 라이브러리(`urllib`, `json`, `csv`)와 이미 있는 `pandas`로 충분합니다. 꼭 필요하면 단톡방에 먼저 말해 주세요. `uv.lock`은 두 사람이 동시에 고치면 반드시 충돌합니다.

### Git 작업 순서

```powershell
git checkout main
git pull
git checkout -b feat/8-weather-previous-runs      # feat/<이슈번호>-<짧은-이름>
```

작업한 뒤:

```powershell
uv run ruff format scripts/fetch_weather.py         # 자기 파일만. '.'로 돌리면 남의 파일까지 바뀜
uv run ruff check --fix scripts/fetch_weather.py
git add scripts/fetch_weather.py data/weather/      # git add . 금지: 자기 파일만
git commit -m "feat: 전날 날씨 예보 수집"
git push -u origin feat/8-weather-previous-runs
gh pr create --title "feat: 전날 날씨 예보 수집" --body "closes #8"
gh pr merge --squash --delete-branch
```

`gh`가 없으면 GitHub 웹에서 PR을 만들고 **Squash and merge**를 누르면 됩니다.

PR 하나에는 자기 이슈 하나만 담습니다. 본문에 `closes #이슈번호`를 쓰면 병합할 때 이슈가 닫히고 칸반 카드가 Done으로 갑니다.

## 3. 공통 형식

- **기간**: 2024-12-01 ~ 2026-11-30 (1분 자료 시작 ~ 가을 할인이 끝난 뒤). 출처에 없는 기간은 README에 적습니다.
- **파일**: CSV, 인코딩 `utf-8-sig` (기존 파일과 같음).
  - **5MB를 넘으면 zip으로 올립니다.** pre-commit이 5MB 넘는 파일의 커밋을 막습니다. pandas는 `pd.read_csv("파일.zip")`으로 zip을 바로 읽습니다.
  - zip도 5MB를 넘으면 연도별로 나눕니다.
- **시각 열 `time`**: 한국 시간, `YYYY-MM-DD HH:MM`, **구간 시작 기준**. `11:00`은 11:00~12:00입니다.
  - 전력거래소 `trade_hour`(1~24)는 구간 끝 기준입니다. 1시는 00:00~01:00이므로 `time = 날짜 + (trade_hour − 1)시`로 바꿉니다.
  - Open-Meteo의 일사량·강수는 "그 시각까지 1시간" 값입니다. 1시간 당겨서 저장합니다. 운량·기온은 순간값이라 그대로 둡니다.
- **날짜 열 `date`**: `YYYY-MM-DD`
- **열 이름**: 영어 소문자 snake_case, 단위는 README에 적습니다. 예외로 B의 발전량 파일만 1분 자료와 같은 한글 발전원 이름을 씁니다.
- **API 원본 응답 캐시**: `data/raw/<자기 폴더 이름>/`에 둡니다. git에 올라가지 않습니다.
- **인증키**: `.env`의 `KPX_API_KEY`(공공데이터포털 일반 인증키, Decoding)를 씁니다. 키는 하나지만 **API마다 활용신청을 따로** 해야 합니다. 개발계정은 API별로 하루 100회까지 호출할 수 있습니다.

### 폴더 README.md에 꼭 쓸 것

1. 출처 (데이터 이름과 URL)
2. 받은 날짜, 기간
3. 열 이름과 단위
4. 다시 받는 명령 (예: `uv run python scripts/fetch_weather.py`)
5. 빠진 기간과 한계

## 4. 역할별 명세

### A. 전날 날씨 예보

목표: 지금 날씨 파일의 누수 문제를 없애고, 지점과 기간을 늘립니다.

- **출처**: Open-Meteo Previous Runs API `https://previous-runs-api.open-meteo.com/v1/forecast` (키 없음)
  - 모델은 `ecmwf_ifs025`. 2024-12-01, 2025-04-12, 2026-10-10 시험 호출에서 전날 예보 값이 나왔습니다. `kma_seamless`는 2024-12와 2026-10이 비어 있어 보조로만 씁니다.
  - 변수(각각 `_previous_day1` = 하루 전에 실행된 예보): `shortwave_radiation`, `cloud_cover`, `temperature_2m`, `precipitation`
  - 비교용으로 접미사 없는 값(가장 최근 예보)도 함께 받습니다.
- **지점** (기존 5곳 + 새 5곳):

  | site | 위도 | 경도 |
  |---|---|---|
  | 전남_나주 | 35.02 | 126.71 |
  | 전남_해남 | 34.57 | 126.60 |
  | 전북_군산 | 35.97 | 126.74 |
  | 충남_서산 | 36.78 | 126.45 |
  | 충북_청주 | 36.64 | 127.49 |
  | 경북_안동 | 36.57 | 128.73 |
  | 경남_진주 | 35.18 | 128.11 |
  | 강원_원주 | 37.34 | 127.92 |
  | 경기_수원 | 37.26 | 127.03 |
  | 서울 | 37.57 | 126.98 |

- **출력**: `data/weather/previous_runs_hourly.csv`
  - 열: `time, site, sido, radiation_d1, cloud_d1, temp_d1, precip_d1, radiation_d0, cloud_d0, temp_d0, precip_d0`
  - `sido`는 site 이름의 앞부분입니다(서울은 `서울`). B의 가중치와 이 열로 이어 붙입니다.
- `scripts/fetch_weather.py`를 고쳐서 받습니다. 기존 Historical Forecast 기능은 옵션으로 남겨도 됩니다.
- **README에 쓸 것**:
  1. `_previous_day1`이 실제로 몇 시에 나온 예보인지. 할인을 전날 18시에 공지한다고 가정할 때 쓸 수 있는 값인지 적습니다.
  2. 기존 Historical Forecast 값과 전날 예보 값의 낮(11~14시) 일사량 평균 절대 차이. 발표에서 "누수 없음"의 근거가 됩니다.
  3. 지점별 결측 비율
- `ev-pilot/`가 이미 같은 API의 **GFS** 예보를 받아 두었습니다(`ev-pilot/ev-pilot/ev_gfs.json`). 겹치지 않게 A는 **ECMWF**로 받습니다. 시간이 되면 두 모델의 낮 일사량 오차를 README에서 비교합니다.

### B. 발전량 연장과 지역별 태양광 비중

**1) 2026-08-05 ~ 2026-11-30 발전원별 발전량**

- 먼저 공공데이터포털의 '1분단위 대한민국 발전원별 발전량' 파일이 2026-08-05 이후로 갱신됐는지 확인합니다. 갱신됐으면 그 파일을 받는 게 가장 쉽습니다(zip으로 `data/generation/`에).
- 갱신되지 않았으면 `uv run python scripts/fetch_kpx_generation.py --start 20260805 --end 20261130`으로 받습니다.
  - 하루 100회 한도라 **오늘(12/21) 밤에 1회차, 내일 아침에 2회차**를 돌려야 마감에 맞습니다.
- 첫 응답에서 다음을 확인하고 README에 적습니다.
  - 시간 해상도
  - **`태양광(PPA)`·`태양광(BTM)` 열이 있는지**
  - 겹치는 2026-08-05 하루로 비교했을 때 1분 자료의 시간 평균과 같은 기준인지
- **출력**: `data/generation/generation_hourly_20260805_20261130.csv`
  - 열: `time` + 1분 자료와 **같은 한글 발전원 이름** (`수력, 유류, 유연탄, 원자력, 양수, 가스, 국내탄, 태양광(시장), 풍력, 신에너지 및 기타, 태양광(PPA), 태양광(BTM), 시장수요(PPA 및 BTM 제외)`)
  - 단위는 MW(1시간 평균)입니다. 기존 탄소집약도 코드의 배출계수 사전(`EF`)을 그대로 쓰려고 열 이름만 한글로 둡니다.

**2) 시도별 태양광 비중**

- **출처**: 공공데이터포털 [15160189](https://www.data.go.kr/catalog/15160189/fileData.json) (2025년 시도별 시간대 태양광 전력거래량, 파일). 날짜별 조회가 필요하면 API [15103243](https://www.data.go.kr/data/15103243/openapi.do)
- **출력**:
  - `data/generation/solar_by_sido_2025.csv` — `time, sido, solar_mwh`
  - `data/generation/solar_sido_weights.csv` — `sido, weight_year, weight_spring, weight_autumn` (열마다 합이 1)
- 시도 이름은 A의 `sido` 값과 맞춥니다: `서울, 부산, 대구, 인천, 광주, 대전, 울산, 세종, 경기, 강원, 충북, 충남, 전북, 전남, 경북, 경남, 제주`. '전북특별자치도' 같은 공식 명칭은 줄여서 씁니다.
- `scripts/solar_sido_weights.py`로 만듭니다.

### C. 전력시장 신호

목적: "낮에 전기가 남는 날"을 보여 주는 신호를 확보합니다. 그런 날에는 추가 충전이 버려질 태양광을 흡수하므로 감축 효과가 진짜입니다. 시간별 평균 배출계수만 쓰면 감축이 과대평가된다는 질문에 대비하는 근거입니다.

**1) 육지 시간별 SMP**

- **출처**: 공공데이터포털 [15086088](https://www.data.go.kr/biz/dcat/metadata/15086088.do) (시간별 계통한계가격, 파일, 매일 갱신) 또는 [15150708](https://www.data.go.kr/catalog/15150708/fileData.json) (육지 일별 시간별 SMP). 빠진 기간은 API [15131225](https://www.data.go.kr/data/15131225/openapi.do)로 채웁니다.
- **출력**: `data/market/smp_hourly.csv` — `time, smp_land` (원/kWh)

**2) 하루 전 수요예측**

- **출처**: API [15131225](https://www.data.go.kr/data/15131225/openapi.do) (계통한계가격 및 수요예측, 하루전 발전계획용)
- 먼저 **과거 날짜가 조회되는지** 1회 호출로 확인합니다.
- 하루치에 1회 호출이라 한도를 생각해 **2026-09~11 → 2026-03~05 → 2025 봄·가을** 순서로 받습니다.
- 전날 공개되는 값이라 모델 입력으로 써도 누수가 없습니다.
- **출력**: `data/market/demand_forecast_hourly.csv` — `time, demand_forecast_mw` (+ API가 주는 다른 열)
- 과거 조회가 안 되면 README에 적고 끝냅니다.

**3) 육지 출력제어 일자**

- **출처**: 전력거래소·정부 보도자료, 국회 자료, 기사. 시간별 공식 공개 자료는 아직 찾지 못했습니다.
- **출력**: `data/market/curtailment_days.csv` — `date, region, note, source_url` (찾은 만큼)

### D. 달력과 참고값

**1) 달력** `data/calendar/calendar.csv` (2024-12-01 ~ 2026-11-30, 하루에 한 줄)

- 열:
  - `date`, `weekday` (0=월요일)
  - `is_weekend`, `is_holiday`, `holiday_name`
  - `is_candidate`: 봄(3~5월)·가을(9~11월)의 주말·공휴일
  - `is_discount_2026`: 실제로 할인한 날
  - `discount_season`: `spring` / `autumn` / 빈칸
- **공휴일 출처**: 한국천문연구원 특일 정보 API (공공데이터포털 [15012690](https://www.data.go.kr/data/15012690/openapi.do)). 대체공휴일·임시공휴일을 포함합니다.
  - `scripts/discount_day_forecast.py`의 `HOLIDAYS` 목록과 대조합니다. 그 파일은 고치지 말고 다른 점만 README에 적습니다.
- **실제 할인일**:
  - 봄: 2026-04-18부터의 주말·공휴일. **종료일은 보도자료로 확인**합니다.
    - `ev-pilot/`는 4/18~5/31의 44일 중 17일(토·일 14일 + 5/1·5/5·5/25)로 재구성했습니다. 특히 5/1이 할인일인지를 출처로 검증하고, 다르면 README에 적습니다.
  - 가을: 2026-09-05 ~ 10-31의 주말·공휴일. 기후에너지환경부가 발표한 21일과 맞는지 검산합니다.
  - 출처 링크를 README에 적습니다.
- `scripts/build_calendar.py`로 만듭니다.

**2) 배출계수** `data/reference/emission_factors.csv`

- 행: 1분 자료의 발전원 12개
- 열: `source, ipcc_lifecycle_g_per_kwh, combustion_g_per_kwh, reference`
  - `ipcc_lifecycle_g_per_kwh`: 지금 코드의 값(IPCC 전과정 중앙값)
  - `combustion_g_per_kwh`: 연소 기준 국가·공식 값
- 출처 후보: 온실가스종합정보센터 국가 고유 배출계수, 전력거래소 전력통계정보시스템(EPSIS), IPCC

**3) 소비자 반응** `data/reference/ev_charging_response.md`

- 기후에너지환경부의 봄 할인 결과: 하루 평균 충전 건수 9.2% 증가 (할인 직전인 3월 대비)
- 할인율: 한전 충전 전력량 요금 50%, 실제 충전요금 최대 15%, 기후부 공공 급속충전기 최대 32%
- 가을 결과, 시간대별 충전량 공개 자료 (있으면)
- 모든 항목에 출처 링크
- 감축량 = 탄소 차이 × 옮겨진 충전량에서, 뒤쪽 값의 근거로 씁니다.

## 5. 일정

| 언제 | 할 일 |
|---|---|
| 12/21(월) 밤 | 이슈 확인, 공공데이터포털 활용신청(승인에 시간이 걸릴 수 있음). B는 발전량 API 1회차 실행, C는 수요예측 과거 조회 확인 |
| 12/22(화) 오전 | B는 2회차 실행. 모두 README 작성 |
| **12/22(화) 12:00** | 4개 PR 병합 |
| 12/22(화) 13:00~ | 새 데이터를 모델에 연결 (별도 이슈) |

## 6. 병합 후 할 일 (별도 이슈로)

- 새 데이터를 `scripts/discount_day_forecast.py`에 연결합니다. 날씨를 전날 예보로 바꾸고, 시험 구간에 2026년 가을을 넣고, 실제 할인일과 비교합니다.
- **딥러닝을 핵심으로 (대회 필수)**: 대회 심사 기준상 트리 모델은 비교 기준으로만 쓸 수 있고, 신경망(MLP, LSTM 등)이 핵심 결과물이어야 합니다.
  - `scripts/discount_day_forecast.py`는 선형회귀와 부스팅 트리뿐입니다.
  - `ev-pilot/`에는 MLP가 있습니다. 두 파이프라인 중 무엇을 본선으로 할지 팀에서 정합니다.
