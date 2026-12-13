# 056_slide_support — 발표 16·17·18번 슬라이드용 일회성 실험

> 상태: **설계 완료, 코드 미작성, 실행 전.** 코드는 `slide-support.py` 하나로 작성하고, **삭제하지 않는다**(그림을 다시 뽑을 때 쓴다).
> 이 실험은 채택·미채택을 정하지 않는다. 발표 슬라이드에 넣을 숫자와 그림을 **최종 모델과 같은 조건**으로 만드는 보고용이다.

## 목적

최종 모델(44개 feature)과 같은 설정으로 세 가지를 한 번에 만든다.

| 슬라이드 | 필요한 것 |
|---|---|
| 16 수급 추가의 효과 | 최종 모델에 투자자별 12개월 순매수를 더했을 때의 IC와 IC 외 통계 |
| 17 소형주 1월 효과 | "1월·시장 상태가 없는 모델"의 달력 월별 IC 그림 (최종 모델과 나란히) |
| 18 1월·시장 상태 추가 | 같은 두 모델의 전체·국면별 비교 표 |

## 전제

- 월별 예측, 뉴스 미사용, 001~040 미참조. 데이터는 `raw/README.md`, `PREPROCESSING.md` 기준.
- **2022-01 이후 데이터는 읽지 않는다**(`LAST_FILE_YM = 202112`). 개발 구간 2009~2021(156개월)만 평가한다.
- 설정은 053·055와 같다: XGBoost, 깊이 5, 학습률 0.05, subsample 0.8, colsample 0.8, min_child_weight 100, 확장 창(2001-02부터),
  평가 연도 Y마다 라벨 ≤ (Y−1)-12로 재학습, 트리 수는 직전 2년 검증 + 조기 종료 100(최대 3000), **난수 시드 42 고정**.
- 결측은 NaN 그대로 둔다. 결측 표시 열은 만들지 않는다. 모든 종목 feature는 매월 순위 [-0.5, 0.5].
- 코드는 053 `final-test.py`를 복사해 평가 연도·입력만 바꾼다(다른 실험 폴더를 import하지 않는다).

## 시리즈

| 시리즈 | 입력 | 개수 | 쓰는 곳 |
|---|---|---|---|
| `full44` | 최종 모델: 가격 5 + 거래 3 + 외국인 보유 3 + 수급 1개월 12 + 수급 3개월 12 + 재무 4 + `is_jan` + 시장 상태 4 | 44 | 16·17·18 기준 |
| `base39` | `full44`에서 `is_jan`과 시장 상태 4개(`mkt_ret_1`, `mkt_ret_3`, `mkt_ret_12`, `mkt_disp`)를 뺀 것 | 39 | 17·18 |
| `flow5` | `full44` + 12개월 순매수 5유형(`ind`, `for`, `trust`, `fin`, `ofin`; 논문이 지목한 유형) | 49 | 16 |
| `flow12` | `full44` + 12개월 순매수 12유형 전부 | 56 | 16 |

### 12개월 순매수 feature 정의 (t월 말에 알 수 있는 값)

```
flowv_<k>_12 = Σ_{m = t-12}^{t-1} ( 순매수거래량_k(m) ÷ 상장주식수(m) )
```

- 가장 최근 달(t)은 제외한다. 매달 비율을 먼저 구한 뒤 합한다(액면분할 왜곡 방지). 상장주식수는 `trading_flow/foreign_holding/`의 `상장주식수`, 0이면 결측.
- 12개월 중 9개월 이상 값이 있어야 계산하고, 모자라면 NaN. 매월 순위로 변환한다.
- 유형 약어와 원천 폴더는 `ind`=`net_individual`, `for`=`net_foreign`, `trust`=`net_trust`, `fin`=`net_financial_investment`,
  `ofin`=`net_other_finance`, `inst`=`net_institution_total`, `pen`=`net_pension`, `insu`=`net_insurance`, `pe`=`net_private_equity`,
  `bank`=`net_bank`, `ocorp`=`net_other_corporation`, `ofor`=`net_other_foreign`.

## 평가 (실행 전 확정, 결과를 보고 바꾸지 않는다)

모든 시리즈에 같은 지표를 계산한다.
- 월별 순위 IC 평균, Newey-West t(lag 4), IC_IR, IC>0 비율, 10분위 롱숏(D10−D1, 동일가중) 월평균과 NW t.
- 국면별 IC: 상승달·하락달, 급등달(시장 수익률 상위 20%)·급락달(하위 20%), 1월·1월 외. 시장 수익률은 그 달 표본 종목 다음 달 수익률의 동일가중 평균이다.
- 연도별 IC (13개 연도).
- **달력 월별 평균 IC**(1~12월, 월마다 13개 평균)와 월별 양수 횟수. 17번 그림용.
- 비교: `flow5 − full44`, `flow12 − full44`(16번), `full44 − base39`(18번)의 월별 IC 차이 평균과 NW t, 연도별 우세 연수(13년 중).

판정은 하지 않는다. 슬라이드에는 나온 숫자를 그대로 쓴다.

## 재현 확인 (로그에 출력)

- `full44`의 전체 IC는 `055_dev_period`의 0.1247과 같아야 한다(같은 코드·같은 시드). 다르면 슬라이드에 쓰지 않고 원인을 먼저 찾는다.

## 모델 입력 feature 전체 목록

| # | 그룹 | 컬럼 | 개수 | 변환 | base39 | full44 | flow5 | flow12 |
|---|---|---|---|---|---|---|---|---|
| 1 | 가격 | `rev_1`, `mom_12_2`, `vol_12`, `log_mcap`, `log_price` | 5 | 매월 순위 | O | O | O | O |
| 2 | 거래 | `turnover_1`, `abn_turnover`, `illiq` | 3 | 〃 | O | O | O | O |
| 3 | 외국인 보유 | `fh_ratio`, `fh_d1`, `fh_d3` | 3 | 〃 | O | O | O | O |
| 4 | 수급 1개월 | `flow_<k>_1` (12개 유형) | 12 | 〃 | O | O | O | O |
| 5 | 수급 3개월 | `flow_<k>_3` (12개 유형) | 12 | 〃 | O | O | O | O |
| 6 | 재무 | `bm`, `ep`, `eps_pos`, `div_yield` | 4 | 〃 | O | O | O | O |
| 7 | 달력 | `is_jan` | 1 | 0/1 | | O | O | O |
| 8 | 시장 상태 | `mkt_ret_1`, `mkt_ret_3`, `mkt_ret_12`, `mkt_disp` | 4 | 원래 값 | | O | O | O |
| 9 | 12개월 순매수 (논문 5유형) | `flowv_<k>_12` | 5 | 매월 순위 | | | O | O |
| 10 | 12개월 순매수 (나머지 7유형) | `flowv_<k>_12` | 7 | 〃 | | | | O |
| | | **합계** | | | **39** | **44** | **49** | **56** |

## 구현 메모

- 한 파일 `slide-support.py`. 시리즈 4개를 같은 데이터 적재·같은 walk-forward로 돈다.
- `--plot-only` 옵션: 학습 없이 `outputs/ic_monthly.csv`를 읽어 17번 그림만 다시 그린다(그림 수정용).
- 4개 시리즈 × 13개 연도 학습이라 053(4개 연도)보다 길다(대략 수 분~십수 분 예상, 미측정).

## 산출물 (`outputs/`)

- `ic_monthly.csv`(156개월 × 4 시리즈), `summary.csv`(지표), `ic_by_regime.csv`, `ic_by_year.csv`, `ic_by_calendar_month.csv`, `diff_tests.csv`, `hparams.csv`
- `fig_ic_by_calendar_month.png`: `base39`(회색)와 `full44`(파랑)의 달력 월별 평균 IC, 1월 강조. 17번에 쓴다.

## 슬라이드에 반영하는 방법 (실행 후)

- 16번: `summary.csv`의 `full44`, `flow5`, `flow12` 행(IC, NW t, IC_IR, IC>0, 롱숏)과 `diff_tests.csv`의 차이.
- 17번: `fig_ic_by_calendar_month.png`와 `ic_by_calendar_month.csv`의 1월 값·양수 횟수.
- 18번: `summary.csv`와 `ic_by_regime.csv`의 `base39`·`full44` 열, `diff_tests.csv`의 차이와 연도별 우세 연수. 현재 슬라이드의 "13년 중 11년"은 이 결과로 바꾼다.
- 슬라이드 문구의 "기본 모델 = 39개", "최종 모델 = 44개"와 이 실험의 시리즈 정의가 일치한다.
- 이후 `docs/make-figures.py`가 이 폴더의 `outputs/ic_monthly.csv`를 읽도록 바꾼다(041·043 파일 참조 제거).

## 실행 (코드 작성 후)

프로젝트 루트에서:
```bash
uv run python members/wooooooooook/056_slide_support/slide-support.py | tee members/wooooooooook/056_slide_support/run.log
```
그림만 다시 그릴 때:
```bash
uv run python members/wooooooooook/056_slide_support/slide-support.py --plot-only
```
