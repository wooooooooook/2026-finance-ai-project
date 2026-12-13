# 041_monthly_ridge_xgb — 월별 순위 예측 기준 실험 (Ridge vs XGBoost)

> 상태: **실행 완료** (2026-12-12, 로그 `run.log`). 코드: `ridge-xgb.py` 하나. 결과 요약은 맨 아래 "결과".

## 목적

- 월말(t) 정보로 다음 달(t+1) 종목별 수익률 **순위**를 예측하는 첫 기준 실험.
- 같은 입력·같은 walk-forward에서 **Ridge, XGBoost, 두 모델 평균 앙상블**을 비교하고, 2001~2021 검증 성능으로
  이후 실험의 기본 모델을 고른다.
- 과제 기준: 테스트(2022~2025) 월별 Rank IC 0.06 이상이면 양호. **이 실험에서는 테스트 구간을 쓰지 않는다.**

## 전제 (AGENTS.md, PREPROCESSING.md)

- 월별 예측, 뉴스 feature 미사용, 001~040 실험은 참고하지 않음.
- 데이터 설명: `raw/README.md`, 전처리 기준: `PREPROCESSING.md`.
- 2022-01 이후 파일은 읽지 않는다: `returns/`는 `warmup_2000`·`train_2001_2021`만, `trading_flow/`·`fundamental/`은
  파일명 `< 202201`만 읽는다.
- 읽기: 종목코드 `dtype=str`, 인코딩 `utf-8-sig`(trading_flow BOM).

## 표본

- 행 = (feature 월 t, 종목). t = 2001-01 ~ 2021-11 (라벨 월 t+1 = 2001-02 ~ 2021-12).
- 종목 = `returns/`의 종목코드에서 `004730`, `217590` 제외.
- 포함 조건: 라벨 `adjusted_monthly_return[t+1]`과 `raw_month_end_market_cap[t]`가 모두 있음.
- 2000년(warmup) 데이터는 2001년 초 시차 feature 계산에만 쓰고 표본 행으로는 쓰지 않는다.

## 라벨

- y = 매월 횡단면에서 r(t+1)의 순위를 [-0.5, 0.5]로 변환한 값(동순위는 평균 순위).

## Feature (모두 t월 말 기준, 44개 = 종목 feature 39 + 거시 5. 결측 플래그 포함 모델 입력 전체는 아래 목록의 79개)

원칙: 보유한 데이터 중 의미 있는 것은 전부 넣는다(feature 선별은 042 이후 검증 성능으로).

| 그룹 | 이름 | 정의 | 원천 |
|---|---|---|---|
| 가격 | `rev_1` | r(t) | returns |
| | `mom_12_2` | ∏(1+r), t-11 ~ t-1 (11개월 중 8개월 이상 있을 때) | returns |
| | `vol_12` | r의 표준편차, t-11 ~ t (8개월 이상) | returns |
| | `log_mcap` | log(시가총액 t) | returns |
| | `log_price` | log(월말 종가 t, 수정 전) | returns |
| 거래 | `turnover_1` | 거래대금(t) ÷ 시가총액(t) | price_change, returns |
| | `abn_turnover` | log(turnover_1 ÷ t-11~t-1 평균 turnover) | 〃 |
| | `illiq` | \|r(t)\| ÷ 거래대금(t) (거래대금 0이면 NaN) | 〃 |
| 외국인 | `fh_ratio` | 보유수량 ÷ 상장주식수 (t) | foreign_holding |
| | `fh_d1`, `fh_d3` | fh_ratio(t) − fh_ratio(t-1), fh_ratio(t) − fh_ratio(t-3) | 〃 |
| 수급 | `flow_ind_1`, `flow_ind_3` | 개인 순매수거래대금 (t / t-2~t 합) ÷ 시가총액(t) | net_individual |
| | `flow_inst_1`, `flow_inst_3` | 기관합계, 동일 | net_institution_total |
| | `flow_pen_1`, `flow_pen_3` | 연기금, 동일 | net_pension |
| | `flow_fin_*`, `flow_insu_*`, `flow_trust_*`, `flow_pe_*`, `flow_bank_*`, `flow_ofin_*`, `flow_ocorp_*`, `flow_ofor_*`, `flow_for_*` (각 `_1`, `_3`) | 금융투자·보험·투신·사모·은행·기타금융·기타법인·기타외국인·외국인, 동일 정의 | net_financial_investment 등 9개 폴더 |
| 거시 | `base_rate`, `fx_change`, `term_spread`, `cpi_yoy`, `kospi_rv` | `macro/train.csv` 값 그대로(이미 lag 적용, 추가 shift 없음). 행 ym = t에 붙임 | macro |
| 펀더멘털 | `bm` | 1 ÷ PBR (PBR > 0일 때, 아니면 NaN) | fundamental |
| | `ep` | 1 ÷ PER (PER > 0일 때, 아니면 NaN) | 〃 |
| | `eps_pos` | EPS > 0 이면 1, EPS = 0 이면 0 (전 종목 0인 달은 NaN) | 〃 |
| | `div_yield` | DIV (0 = 무배당으로 유지, 2008-08~11은 NaN) | 〃 |

결정 근거:
- 투자자 유형 13개 중 `net_all`(종목별 순매수 합 0)을 뺀 12개를 모두 쓴다. 외국인 순매수는 2013년 이전
  커버리지가 낮고(`raw/README.md` 주의사항 1), 사모(2008-06~)·기타법인(2009-03~)·기타외국인(2003-12~)은
  시작 전 구간이 전부 NaN이다. 결측은 아래 플래그로 처리한다. 외국인은 지분율 변화(`fh_*`)도 함께 쓴다.
- **쓰지 않는 것**:
  - `debt_raw.csv`: 공시일이 없어 지연 규칙을 정해야 하고, 12월 결산이 아닌 56종목의 분기 대응도 확인 필요 → 보류.
  - 주식수 변화: 12개월 기준 변화가 있는 셀이 25.7%(증가 21.8%, 감소 3.9%, 2000~2021)이지만 액면분할·
    무상증자(가치 변화 없음)와 유상증자(희석)가 구분되지 않음 → 보류.
  - `net_all`, `price_change` 시가·종가·등락률(수정주가 아님, `returns`와 중복), 한도소진률(지분율과 중복),
    EPS·BPS·DPS 원래 값(주당 금액이라 종목 간 비교 불가 → PER·PBR·DIV로 대신), ISIN·회사명.
- 결측 처리: 투자자 유형 행이 없으면 순매수는 NaN(0 채움 금지). `016880` 2007-05 외국인 지분율은 NaN.
  fundamental 0 처리는 `PREPROCESSING.md` 7번.

## 모델 입력 feature 전체 목록

코드(`ridge-xgb.py`)에서 모델에 실제로 들어가는 컬럼 **79개** = 순위 feature 39 + 결측 플래그 35 + 거시 5.
Ridge와 XGBoost가 같은 79개를 쓴다(Ridge만 순위 feature의 NaN → 0, 거시 표준화).

| # | 그룹 | 컬럼 | 개수 | 변환 |
|---|---|---|---|---|
| 1 | 가격 | `rev_1`, `mom_12_2`, `vol_12`, `log_mcap`, `log_price` | 5 | 매월 순위 [-0.5, 0.5] |
| 2 | 거래 | `turnover_1`, `abn_turnover`, `illiq` | 3 | 〃 |
| 3 | 외국인 보유 | `fh_ratio`, `fh_d1`, `fh_d3` | 3 | 〃 |
| 4 | 수급 1개월 | `flow_ind_1`, `flow_inst_1`, `flow_pen_1`, `flow_fin_1`, `flow_insu_1`, `flow_trust_1`, `flow_pe_1`, `flow_bank_1`, `flow_ofin_1`, `flow_ocorp_1`, `flow_ofor_1`, `flow_for_1` | 12 | 〃 |
| 5 | 수급 3개월 | `flow_ind_3`, `flow_inst_3`, `flow_pen_3`, `flow_fin_3`, `flow_insu_3`, `flow_trust_3`, `flow_pe_3`, `flow_bank_3`, `flow_ofin_3`, `flow_ocorp_3`, `flow_ofor_3`, `flow_for_3` | 12 | 〃 |
| 6 | 펀더멘털 | `bm`, `ep`, `eps_pos`, `div_yield` | 4 | 〃 |
| 7 | 결측 플래그 | 위 1~6 중 `rev_1`, `log_mcap`, `log_price`, `turnover_1`을 뺀 35개 각각의 `<이름>_na` (예: `mom_12_2_na`, `flow_bank_1_na`, `bm_na`) | 35 | 0/1 그대로 |
| 8 | 거시 | `base_rate`, `fx_change`, `term_spread`, `cpi_yoy`, `kospi_rv` | 5 | Ridge: 학습 구간 기준 표준화, XGBoost: 원래 값 |

수급 약어: `ind` 개인, `inst` 기관합계, `pen` 연기금, `fin` 금융투자, `insu` 보험, `trust` 투신, `pe` 사모,
`bank` 은행, `ofin` 기타금융, `ocorp` 기타법인, `ofor` 기타외국인, `for` 외국인. 각 feature의 정의는 위 "Feature" 표 참고.

## 전처리

- 종목별 feature(거시 제외)는 **매월 횡단면 순위 → [-0.5, 0.5]**로 변환(그 달 NaN이 아닌 종목끼리). 월 내부에서만
  계산하므로 미래 통계가 섞이지 않는다.
  - 순위를 매기는 모집단은 **t월 시가총액이 있는 종목 전체**다(라벨 유무로 거르기 전). t+1월 상장폐지·거래정지
    여부(미래 정보)가 feature 순위에 영향을 주지 않게 하기 위함. 그다음 라벨이 있는 행만 학습·평가에 쓴다.
- 3개월 순매수(`flow_*_3`)는 t-2~t 세 달 모두 행이 있을 때만 계산한다(빠진 달을 0으로 보지 않기 위해).
- 비율 계산 중 생긴 ±inf(분모 0 등)는 NaN으로 바꾼다.
- 결측 플래그: 결측이 생기는 feature(`fh_*`, `flow_*`, `bm`, `ep`, `eps_pos`, `div_yield`, `mom_12_2`, `vol_12`,
  `abn_turnover`, `illiq`)에 `*_na`(0/1) 플래그를 추가. 두 모델이 같은 입력을 쓴다.
- Ridge: scikit-learn Ridge는 NaN을 받지 않으므로 순위 변환 후 NaN → 0(그 달 중간 순위 = "정보 없음")으로 채우고,
  결측 자체의 효과는 `*_na` 플래그가 맡는다. XGBoost: NaN을 그대로 둔다.
- 거시 5개: 같은 달 모든 종목이 같은 값이라 순위 변환하지 않는다. Ridge에는 **각 학습 구간의** 평균·표준편차로
  표준화해서 넣는다(검증·예측 구간 통계 사용 금지). XGBoost에는 원래 값을 넣는다.
  - 참고: Ridge에서 거시 변수는 그 달 모든 종목의 예측값을 같은 만큼 움직이므로 순위(IC)에는 영향이 없다.
    XGBoost에서는 종목 feature와의 상호작용(예: 변동성 높은 달의 모멘텀)으로 쓰일 수 있다.

## 모델

| 모델 | 설정 | 검증에서 고르는 것 |
|---|---|---|
| Ridge | 절편 포함, feature는 이미 순위 스케일 | alpha ∈ {0.1, 1, 10, 100, 1000} |
| XGBoost | `tree_method=hist`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_weight=100`, 최대 2000 트리, 검증 RMSE 기준 early stopping 100 | `max_depth` ∈ {3, 5}, 트리 수 |
| 앙상블 | 두 모델 예측을 매월 순위로 바꿔 평균 | 없음 |

## Walk-forward (확장 창, 1년마다 재학습)

평가 연도 Y = 2009 ~ 2021 (라벨 월 기준, 13년 156개월). 각 Y마다:

1. 학습: 라벨 2001-02 ~ (Y-3)-12, 검증: 라벨 (Y-2)-01 ~ (Y-1)-12 → 위 하이퍼파라미터 선택(검증 월별 IC 평균 최대).
2. 고른 설정으로 라벨 2001-02 ~ (Y-1)-12 전체에 다시 학습(XGBoost 트리 수는 1단계 값 사용).
3. Y년 12개월 예측.

feature가 t월, 라벨이 t+1월 하나뿐이라 학습 마지막 라벨((Y-1)-12)과 예측 첫 feature((Y-1)-12)가 겹치지 않는다.
랜덤 시드 고정.

## 평가 (2009-01 ~ 2021-12 표본외, 156개월)

- 월별 Rank IC(예측 vs r(t+1) Spearman): 평균, 표준편차, IC_IR(평균/표준편차), Newey-West t값
  (lag = 4 = ⌊4·(156/100)^(2/9)⌋), IC > 0인 달 비율.
- 10분위 동일가중 포트폴리오: 분위별 평균 월수익률, 롱숏(10분위 − 1분위) 평균·t값.
- 기간별 IC: 2009~2013 / 2014~2017 / 2018~2021.
- 참고 출력: Ridge 계수(마지막 학습), XGBoost feature 중요도(gain).

**판정**: 세 모델 중 표본외 IC 평균이 가장 높은 것을 이후 실험의 기본 모델로 둔다. 차이가 작으면(월별 IC
차이의 Newey-West t < 2) 더 단순한 Ridge를 기본으로 둔다. 테스트 구간은 최종 모델 확정 후 한 번만 평가한다.

## 산출물

- `ridge-xgb.py`: 단일 스크립트(데이터 로드 → feature → walk-forward → 평가)
- `outputs/` (실행 시 생성)
  - `summary.csv`: 모델별 IC 평균·표준편차·IC_IR·NW t·적중률, 기간별 IC, 롱숏 평균·NW t
  - `ic_diff.csv`: xgb−ridge, ens−ridge 월별 IC 차이의 평균·NW t
  - `ic_monthly.csv`, `decile_returns.csv`, `predictions.csv`(표본외 예측 전체)
  - `hparams.csv`: 연도별 선택된 alpha·depth·트리 수와 검증 IC
  - `ridge_coef.csv`, `xgb_importance.csv`: 마지막(2021년 예측용) 학습 모델 기준
  - `feature_coverage_by_year.csv`: feature별·연도별 비결측 비율
- 실행 로그: `run.log`

## 실행 (구현 후)

프로젝트 루트에서:

```bash
uv run python members/wooooooooook/041_monthly_ridge_xgb/ridge-xgb.py | tee members/wooooooooook/041_monthly_ridge_xgb/run.log
```

## 결과 (2026-12-12 실행, 표본외 라벨 2009-01 ~ 2021-12, 156개월)

표본: 172,654행, 251개월, 월 636~752종목. t월 유니버스 173,124행 중 라벨이 없어 빠진 행은 470개(0.3%)뿐이라
"다음 달 거래 종목만 남기는" 생존 선택의 영향은 작다.

| 모델 | IC 평균 | IC 표준편차 | IC_IR | NW t | IC > 0 비율 | 2009–13 | 2014–17 | 2018–21 | 롱숏(D10−D1) 월평균 | 롱숏 NW t |
|---|---|---|---|---|---|---|---|---|---|---|
| Ridge | 0.0936 | 0.121 | 0.77 | 9.9 | 77.6% | 0.110 | 0.076 | 0.090 | 1.31% | 2.5 |
| **XGBoost** | **0.1054** | 0.109 | **0.97** | **13.0** | **83.3%** | 0.124 | 0.090 | 0.097 | **2.28%** | **5.1** |
| 앙상블 | 0.1040 | 0.119 | 0.87 | 11.4 | 80.8% | 0.122 | 0.087 | 0.098 | 2.06% | 4.1 |

- 월별 IC 차이: XGBoost − Ridge = +0.0118 (NW t 3.29), 앙상블 − Ridge = +0.0104 (NW t 6.14).
- **판정(README 규칙)**: XGBoost가 IC 평균 최고이고 Ridge 대비 NW t ≥ 2 → **이후 기본 모델은 XGBoost**.
  앙상블은 XGBoost보다 낮아 이득이 없다.

### 해석

1. **Ridge·XGBoost 모두 13개 평가 연도의 연평균 IC가 전부 양수**다(XGBoost 연평균 최저 2015년 0.054, 최고 2021년 0.160).
   검증 IC 평균(Ridge 0.094, XGBoost 0.111)과 표본외 IC(0.094, 0.105)가 거의 같아서, 하이퍼파라미터 선택으로
   인한 과대평가는 작다.
2. **XGBoost가 Ridge보다 꾸준히 낫다.** 기간 3개 모두 높고, IC 변동성은 더 낮고(0.109 vs 0.121), IC가 음수인 달도
   적다(26 vs 35개월). 비선형·상호작용에서 이득이 있다는 뜻.
3. **예측력이 하위 쪽에 몰려 있다.** 10분위 수익률은 D2~D9가 월 1.3~1.7%로 평평하고, D1(최하위)이 크게 낮다
   (Ridge 0.31%, XGBoost −0.16%). XGBoost는 D10(2.11%)도 구분하지만 Ridge는 D10이 D3~D9와 비슷하다. 즉 "떨어질
   종목 고르기"가 주된 신호다.
4. **Ridge 계수 부호가 알려진 이상현상과 일치**(2021 학습 모델): 변동성(−), 12-2 모멘텀(+), 단기 반전(−), B/M(+),
   회전율(−), 배당수익률(+), 규모(−). 파이프라인이 비정상적으로 동작한다는 징후는 없다.
5. **XGBoost 중요도 상위**: 회전율, `flow_bank_1_na`(은행이 그 달 거래하지 않은 종목 = 소형·저유동성의 대리변수로
   추정), 배당수익률, 변동성, 반전, 모멘텀. 거시 5개도 gain 1.9~2.5로 쓰이고 있다(종목 feature와의 상호작용).
   79개 입력 중 48개만 분할에 쓰였다.
6. **Ridge alpha는 사실상 의미가 없다**: alpha 0.1~1000 사이 검증 IC 차이가 소수 넷째 자리 수준. 표본이 10만 행
   이상이라 이 범위의 규제는 거의 작동하지 않는다(사실상 OLS).
7. **최악의 달이 1월에 몰려 있다**: XGBoost IC 하위 5개월 중 3개가 1월(2018-01 −0.22, 2019-01 −0.15, 2015-01 −0.13).
   1월에 소형·과거 손실 종목이 반등하는 "1월 효과"와 모델의 하위 신호가 충돌하는 것으로 추정(미확인).

### 주의 (해석 한계)

- **IC 0.10은 문헌에서 흔히 보는 0.03~0.05보다 높다.** 동일가중·전 종목(소형주 포함) 기준이라 소형·저유동성
  종목의 이상현상이 IC를 끌어올렸을 가능성이 크다. 미래 정보 누출이 없는지 042에서 별도로 점검한다.
- `fundamental`(KRX PER/PBR)이 **그 시점에 공시된 EPS·BPS 기준인지, 나중에 수정된 값인지는 확인하지 않았다.**
  수정값이라면 `bm`·`ep`에 누출이 있을 수 있다.
- 롱숏 수익률은 거래비용·공매도 제약을 반영하지 않은 참고값이다(과제 기준은 IC).
- 테스트 구간(2022~2025)은 아직 보지 않았다.

다음 실험: `042_*` README 참고.
