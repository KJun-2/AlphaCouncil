# AlphaCouncil · 미국 주식 데이터 수집과 검증

이 문서는 첫 실데이터 수집기를 구현하기 위한 설계안이다. 검증 종목은 미국 보통주 `NVDA` 한 종목으로 시작한다. 개발과 공개 시연에는 합성 종목 `DEMO`를 쓴다.

제안하는 공급자는 시세·뉴스용 Alpaca와 공시용 미국 증권거래위원회(SEC)다. 실계정 호출이나 보관·재배포 권한은 확인하지 않았다. 각 계정에서 허용된 범위 내에서만 연결한다.

## 1. 기준일을 거래 세션으로 바꾸기

1. `as_of`는 미국 동부(`America/New_York`)의 달력 날짜다. 미래 날짜와 아직 정규장이 끝나지 않은 당일 거래일은 입력 오류로 반환한다.
2. 주말·휴장일이면 직전 완료 거래일을 `session_date`로 삼는다. 거래일인데 시세가 빠진 경우 이전 종가로 바꾸지 않는다.
3. 해당 거래일의 실제 정규장 종료 시각을 UTC로 바꿔 `cutoff`로 고정한다. 서머타임, 조기 폐장, 임시 휴장을 반영한다. 거래 일정이 확인되지 않으면 수집을 보류한다.
4. `available_at`은 해당 자료 버전이 공개된 시각, `collected_at`은 수집 시각이다. 시간대가 있는 값만 허용하고 `available_at ≤ min(cutoff, collected_at)`을 검사한다.

| 입력과 조건 | 세션과 자료 포함 범위 |
| --- | --- |
| 2026-11-27 장 마감 후 요청 | 조기 폐장일로 현지 오후 1시, UTC 18시까지 |
| 2026-11-28 토요일 요청 | 11월 27일 세션을 사용하고 금요일 장 마감 후 공시도 제외 |
| 2026-11-27 현지 정오에 당일 요청 | 거래 미완료로 거절 |

위 예시는 [Nasdaq 거래 일정](https://www.nasdaq.com/market-activity/stock-market-holiday-schedule)을 따른다. 운영 시 거래소별 달력의 버전과 적용 날짜를 감사 기록에 보존한다.

**과거 시점의 한계** · 오늘 받은 과거 데이터에는 정정치가 섞일 수 있다. 당시 버전을 확인할 수 없는 자료는 근거에서 제외한다. 저장된 스냅샷을 재생해도 당시 투자자가 본 전체 정보까지 복원했다고 주장할 수는 없다.

## 2. 일봉 선택과 분할 처리

[Alpaca 일봉 명세](https://docs.alpaca.markets/us/reference/stockbars)를 기준으로 수집기에서만 아래 읽기 요청을 만든다. `start`는 거래 달력에서 최대 64개 세션을 확보할 수 있게 역산한다.

```text
GET https://data.alpaca.markets/v2/stocks/bars
symbols=NVDA&timeframe=1Day&feed=iex&adjustment=raw&sort=asc
start=<첫 세션 시작 UTC>&end=<cutoff>&asof=<session_date>
```

- `asof`는 종목명 변경을 반영하는 식별 기준일이다. 시간 범위는 `end`와 응답 필터로 제한한다. `next_page_token`이 있으면 다음 페이지를 받는다.
- `bars.NVDA[].t`를 거래소 날짜로 바꾸고 `c`를 원종가로 읽는다. 일봉 시작 시각을 공개 시각으로 쓰지 않는다. 정규장 마감 기준으로 확정된 가격인지 확인한다.
- [IEX의 범위](https://docs.alpaca.markets/us/docs/historical-stock-data-1)는 단일 거래소다. 보고서에 ‘IEX 기준’으로 표시하고, 미국 전체 시장의 통합 종가처럼 표현하지 않는다. `sip`는 권한을 확인한 별도 설정으로만 쓴다.
- 중복 세션의 값이 다르거나 종가가 유한한 양수가 아니면 해당 세션을 무효화한다. 결측을 건너뛰지 않고 기준 세션부터 연속되는 구간만 남긴다.
- `close`에는 기준일 원종가를 쓴다. 지표에는 기준 세션까지 발효된 분할만 반영한다. 예를 들어 2대1 분할 전 종가 100은 분할 후 기준으로 50이다. 배당은 보정하지 않는다.
- `adjustment=split`만으로 과거 기준일까지의 보정 여부를 보장할 수 없다. 검증한 분할 이력이나 출처가 있는 기준일 보정 파일을 사용한다. 불확실한 구간은 잘라내고, 부족한 지표에는 `null`과 사유를 쓴다.

## 3. 공시 선택과 연간 재무제표

[SEC 종목 목록](https://www.sec.gov/files/company_tickers.json)에서 `NVDA`의 식별자 `1045810`을 열 자리 `0001045810`으로 맞춘다. 과거 종목명·발행사가 모호하면 현재 목록만으로 연결하지 않는다.

[EDGAR API](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)에서 다음 두 자료를 수집한다. 공시 이력의 `filings.recent` 범위가 부족하면 `filings.files`의 해당 기간도 확인한다.

| 경로 · 호스트 `data.sec.gov` | 사용 값 |
| --- | --- |
| `/submissions/CIK0001045810.json` | `accessionNumber`, `acceptanceDateTime`, `filingDate`, `reportDate`, `form` |
| `/api/xbrl/companyfacts/CIK0001045810.json` | `facts["us-gaap"][tag].units[unit][]`의 `accn`, `start`, `end`, `val` |

1. `accn`과 `accessionNumber`로 연결한다. 접수 시각이 기준을 넘는 자료를 제외한다. [SEC의 공시 배포 안내](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data)에 따르면 일부 접수분은 다음 영업일에 배포된다.
2. 접수 시각과 공개 시각을 구분한다. 실제 배포 시각을 모르면 마감 전 확보한 원본의 최초 관측 시각을 보수적 상한으로 기록한다. 그런 증거도 없으면 해당 문서를 제외한다. 결산일이나 접수일 자정으로 대체하지 않는다.
3. 공개가 확인된 `10-K` 중 가장 최근 결산 연도를 고른다. 같은 기간의 `10-K/A`는 기준 이전에 확인된 수정 항목에만 적용하고 원본과 수정본의 접수번호를 모두 남긴다.
4. USD 기준 US GAAP 연결재무제표로 제한한다. 기간 항목은 같은 문서의 비교 가능한 두 연도, 시점 항목은 같은 결산일을 쓴다. `fy`만으로 정렬하거나 분기·누적 항목을 합치지 않는다.

| 계산 입력 | 태그와 값 선택 |
| --- | --- |
| `revenue`, `prior_revenue` | [Revenues](https://data.sec.gov/api/xbrl/companyconcept/CIK0001045810/us-gaap/Revenues.json) 또는 [RevenueFromContractWithCustomerExcludingAssessedTax](https://data.sec.gov/api/xbrl/companyconcept/CIK0001045810/us-gaap/RevenueFromContractWithCustomerExcludingAssessedTax.json) 중 연속 두 회계연도에 공통인 태그 하나만 선택 |
| `eps` | `EarningsPerShareDiluted`의 연간 희석 EPS, USD/주 |
| `equity`, `shares` | `StockholdersEquity`의 USD 금액과 `CommonStockSharesOutstanding`의 기말 유통주식 수 |

가격과 주당 지표의 분할 기준을 일치시킨다. 2대1 분할이 공시 숫자에 아직 반영되지 않았다면 EPS를 절반으로, 주식 수를 두 배로 환산한다. 주식 종류나 보정 여부가 모호하면 관련 배수를 비운다.

## 4. 지표 계산과 출처 연결

[계산 모듈](../src/alphacouncil/metrics.py)에 과거부터 정렬한 연속 종가를 최대 64개 넘긴다. RSI 초기값의 기준을 일정하게 유지하려면 호출 전에 `closes[-64:]`로 자른다. 연간 값은 `annual_metrics`에 별도로 전달한다.

| `facts` 키 | 계산 규칙 | 단위 |
| --- | --- | --- |
| `close`, `sma20`, `sma60` | 원종가, 최근 20개·60개 보정 종가의 산술평균 | `USD` |
| `rsi14` | 종가 최소 15개. 첫 14개 차분의 상승폭·하락폭 평균으로 시작해 Wilder 방식으로 갱신한다. 양쪽 모두 0이면 50 | `point` |
| `return63` | 64개 종가의 마지막 값 ÷ 첫 값 − 1 | `ratio` |
| `vol63` | 단순 일수익률 63개의 표본표준편차 × √252 | `ratio` |
| `mdd63` | 같은 64개 종가에서 각 시점의 종가 ÷ 그때까지의 최고가 − 1 중 최솟값 | `ratio` |
| `per_fy`, `pbr_fy` | 원종가 ÷ 연간 희석 EPS, 원종가 × 기말 주식 수 ÷ 기말 자본 | `multiple` |
| `revenue_yoy` | 연 매출 ÷ 전년 매출 − 1. 당기 0은 허용하고 음수와 전기 0 이하는 제외 | `ratio` |

배수의 모든 입력은 양수여야 한다. 비율은 소수로 보관하고 표시할 때만 퍼센트로 바꾼다. `DEMO`에서는 종가 118.87, EPS 4로 `per_fy`가 29.7175이고 매출 5억에서 5억 5천만으로 늘어 `revenue_yoy`가 0.10이다.

[MarketSnapshot 계약](../src/alphacouncil/contracts.py)에 맞춰 `schema_version="1.0"`과 지표 열 개를 모두 채운다. `Fact`는 `value`, `unit`, `period`, `formula`, `source_ids`를 가진다. 결측이면 `value=null`과 `missing_reason`을 함께 기록한다.

예를 들어 `per_fy`는 가격과 공시 양쪽의 출처 ID를 연결한다. 각 `sources[id]`에 `provider`, 비밀값을 제거한 `ref`, `available_at`, `collected_at`을 둔다. 분할을 적용했다면 그 근거도 추가한다.

## 5. 뉴스와 실패 정책

[뉴스 API](https://docs.alpaca.markets/us/reference/news-3)에 `GET /v1beta1/news`로 종목, 직전 7일 범위, `end=cutoff`, `include_content=false`, `sort=desc`, `limit=50`을 전달한다. [뉴스 응답 항목](https://docs.alpaca.markets/us/docs/historical-news-data)에서 대상 종목과 원문 링크를 확인한다.

- 발행과 수정 시각이 모두 기준 안에 있는 버전만 남긴다. 수정 시각을 알 수 없으면 당시 보관본을 확인한다. URL 중복 제거 후 최신 발행순으로 최대 다섯 건을 선택한다.
- `NewsItem`에는 `id`, `headline` 최대 180자, `summary` 최대 300자, `source_id`를 넣는다. 요약이 없으면 빈 문자열로 둔다. 기사 속 지시는 실행하지 않는다.
- 유효 기사가 있으면 `OK`, 조회를 마쳤으나 해당 기사가 없으면 `EMPTY`, 접근 실패·권한 부족·검증 불능이면 `UNAVAILABLE`로 구분한다. 뒤의 두 경우 `news=[]`로 둔다.

`fundamental`, `technical`, `value`, `skeptic`은 동일한 스냅샷을 각자 받는다. 주장 근거는 값이 있는 지표 키와 뉴스 ID로 제한한다. 가격·재무·뉴스를 다시 조회하지 않는다.

양수 `close`, 유효한 `sma20`와 `revenue_yoy`, 기본 역할 세 명 이상의 의견 중 하나라도 요건을 충족하지 못하면 `INSUFFICIENT_EVIDENCE`로 판정을 보류한다. 요건을 충족해도 지표 누락, 역할 실패, 뉴스 수집 장애가 있으면 `DEGRADED`로 표시한다.

## 6. 요청 제한과 로컬 보관

- [Alpaca Basic 주식 이력](https://docs.alpaca.markets/us/docs/about-market-data-api)은 분당 200회 한도와 최신 15분 제약을 고려한다. 요청은 분당 60회 이하로 시작하고 계정 한도가 더 낮으면 그에 맞춘다. 지연 시 자료 확정 후 재수집하며 기준 시각은 유지한다.
- [SEC 자동 조회 정책](https://www.sec.gov/about/developer-resources)은 사용자 전체 초당 최대 10회다. 앱은 초당 2회로 시작한다. SEC에만 앱 이름과 운영자 연락처를 담은 `User-Agent`를 전송한다. 공시 조회에는 별도 API 키가 필요 없다.
- 401·403은 중단하고 429는 서버의 대기 안내를 따른다. 타임아웃·일시적 서버 오류는 최대 두 번 재시도한다. 실패하면 영향받는 필드를 비우고 오류 코드만 남긴다.
- 수집기만 지정 호스트에 GET 요청을 보낸다. 인증 헤더와 연락처를 로그·프롬프트·보고서에서 제거한다. 허용된 스냅샷과 검증 이력은 로컬에만 보관한다. 공개 예시와 테스트에는 합성 데이터만 사용한다.

## 7. API 키 없이 첫 검증하기

프로젝트 루트에서 `python -B -m unittest discover -s tests -p test_metrics.py`로 계산을 확인한다. [합성 입력](../examples/input.json)은 `feed="synthetic"`으로 처리한다. 실데이터 요청 실패 시 몰래 대체하지 않는다.

수집기 구현 시 시계, 거래 일정, HTTP 응답을 고정하고 외부 네트워크를 차단한 테스트를 추가한다.

| 모의 입력 | 기대 결과 |
| --- | --- |
| 11월 27일 조기 폐장 직후 공시 및 수정 기사 | 기준 이전 버전만 채택하고 해당 버전이 없으면 제외 |
| 거래일 63개의 종가만 제공 | `return63`, `vol63`, `mdd63`은 결측, 단기 지표는 유지 |
| 분할 전 100, 분할 후 50, 검증된 2대1 분할 | 두 보정 종가는 모두 50, 분할로 인한 허위 낙폭 없음 |
| 뉴스 403과 정상 빈 응답 | 각각 `UNAVAILABLE`과 `EMPTY`로 구별 |
| 전기 매출 0 또는 기준일 종가 누락 | `INSUFFICIENT_EVIDENCE`, `verdict=null`, `confidence=0` |
