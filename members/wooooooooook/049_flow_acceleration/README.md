# 049_flow_acceleration — 투자자별 수급 변화(가속) feature

> 상태: **코드 작성 완료, 실행 전.** 코드: `flow-acceleration.py` 하나(048 코드에서 데이터 로드·feature·평가 함수를 import 없이 복사·수정).

## 배경

- 기준선 = 043 D(`jan_mkt`): feature 79개, 최종 설정(깊이 5, 학습률 0.05, 확장 창)에서 XGBoost 표본외 IC 0.1242 (047 exp, 048 `fixed`).
- 044에서 논문 방식의 **12개월 누적 순매수**(직전 1개월 제외, 가격 모멘텀 12-2와 같은 구조)를 넣었으나 증분이 없어 미채택이었다.
  기존 수급 feature는 `flow_<k>_1`(t월 순매수대금 ÷ 시가총액)과 `flow_<k>_3`(t-2~t 합)이다.
- 이번에는 수준이 아니라 **변화(가속)**, 즉 최근 1개월 수급이 직전 몇 달 평균보다 늘었는지를 본다.
  모멘텀의 다른 변형이라 044와 같은 정보가 아니다. 다만 `flow_1`과 `flow_3`이 이미 들어 있어서 일부는 모델이 스스로 만들 수 있다.
  그래서 증분은 작을 것으로 예상한다(사전 예상; 042·044에서 비슷한 패턴).

## 목적

1. 수급 가속 feature가 다음 달 수익률 순위와 단독으로 관련 있는지 본다(진단).
2. 79개에 더했을 때 표본외 IC가 오르는지 확인한다(증분).

## 신규 feature (t월 말에 알 수 있는 값)

유형 k(12개)마다, `r_k(m) = 순매수거래대금_k(m) ÷ 시가총액(m)` (= 기존 `flow_<k>_1`의 순위 변환 전 값)일 때:

```
facc_<k>_3 = r_k(t) − mean( r_k(t-3), r_k(t-2), r_k(t-1) )              3개월 모두 있어야 계산
facc_<k>_6 = r_k(t) − mean( r_k(t-6), ..., r_k(t-1) )                   6개월 중 4개월 이상 있어야 계산
```

- 매월 종목 간 순위 [-0.5, 0.5]로 변환한다(기존 feature와 같음).
- 결측은 NaN 그대로 둔다. 새 feature의 `_na` 플래그는 만들지 않는다(XGBoost만 쓰고, 결측은 트리가 직접 처리).
- 기준 시점 t의 `r_k(t)`는 그 달 말에 알 수 있다. `t-1` 이전 평균은 과거 값이므로 누수가 없다.

## 실행 변형 (같은 walk-forward: 2009~2021, 확장 창, 1년마다 재학습, 직전 2년 검증)

| 변형 | 입력 | 개수 |
|---|---|---|
| A `base` | 043 D와 같은 79개 | 79 |
| B `acc3` | A + `facc_<k>_3` 12개 | 91 |
| C `acc6` | A + `facc_<k>_6` 12개 | 91 |

- 모델: XGBoost, 최종 설정 고정(`max_depth 5`, `learning_rate 0.05`, `subsample 0.8`, `colsample_bytree 0.8`, `min_child_weight 100`),
  트리 수만 매년 검증 RMSE 조기 종료(100라운드, 최대 3,000)로 정한다. 시드 41. Ridge는 쓰지 않는다.
- A는 047 `exp`·048 `fixed`와 같은 설정이므로 IC 0.1242가 재현되어야 한다. 로그에 재현 여부를 출력한다.
- 두 변형을 합친 모델은 만들지 않는다(비교 횟수를 줄이기 위해).
- 테스트 구간(2022~2025)은 쓰지 않는다.

## 평가

- IC 평균, NW t(lag 4), IC_IR, 적중률, 10분위 롱숏, 연도별 IC, 국면별 IC(상승·하락, 급등·급락, 1월·1월 외)
- 진단: 12개 유형 × {`flow_1`(기존), `facc_3`, `facc_6`}의 단독 월별 Spearman IC와 NW t (평가 구간 156개월)
- B·C의 마지막 학습 모델(2021 예측용)에서 신규 feature의 gain 순위와 비중

## 판정 (실행 전 확정)

B·C 각각 A 대비, 아래 세 가지를 **모두** 만족하면 후보로 둔다.
1. 전체 월별 IC 차이 평균 > 0 **그리고** NW t ≥ 2.0
2. 급등달(상위 20%) IC 차이 평균 > −0.02
3. 2009~2015와 2016~2021 **두 구간 모두** IC 차이 평균 > 0

후보가 둘 다 통과하면 IC 차이가 큰 쪽을 고르되, 차이가 0.002 이내이면 B를 고른다. 통과하지 못하면 A(79개)를 유지한다.
단독 IC가 유의해도 판정 1~3을 통과하지 못하면 채택하지 않는다(042 순발행, 044 12개월 순매수와 같은 원칙).

엄격하게 잡은 이유: 2009~2021 구간을 041~048에서 반복해서 썼고, feature가 12개 늘며, 앞선 수급 feature(044)에서도 증분이 없었다.
세 번째 조건(두 구간 부호)은 044 판정에 없던 것으로, 한쪽 구간에서만 나오는 우연한 개선을 거르기 위해 추가했다.

## 모델 입력 feature 전체 목록

기본 79개는 043 D와 같다(아래 표). 신규 24개(`facc_<k>_3`, `facc_<k>_6`)는 위 신규 feature 절 참고.

| # | 그룹 | 컬럼 | 개수 | 변환 |
|---|---|---|---|---|
| 1 | 가격 | `rev_1`, `mom_12_2`, `vol_12`, `log_mcap`, `log_price` | 5 | 매월 순위 [-0.5, 0.5] |
| 2 | 거래 | `turnover_1`, `abn_turnover`, `illiq` | 3 | 〃 |
| 3 | 외국인 보유 | `fh_ratio`, `fh_d1`, `fh_d3` | 3 | 〃 |
| 4 | 수급 1개월 | `flow_ind_1`, `flow_inst_1`, `flow_pen_1`, `flow_fin_1`, `flow_insu_1`, `flow_trust_1`, `flow_pe_1`, `flow_bank_1`, `flow_ofin_1`, `flow_ocorp_1`, `flow_ofor_1`, `flow_for_1` | 12 | 〃 |
| 5 | 수급 3개월 | `flow_<k>_3` (위 12개 유형) | 12 | 〃 |
| 6 | 펀더멘털 | `bm`, `ep`, `eps_pos`, `div_yield` | 4 | 〃 |
| 7 | 결측 플래그 | 1~6 중 `rev_1`, `log_mcap`, `log_price`, `turnover_1`을 뺀 35개 각각의 `<이름>_na` | 35 | 0/1 |
| 8 | 달력 | `is_jan` | 1 | 0/1 |
| 9 | 시장 상태 | `mkt_ret_1`, `mkt_ret_3`, `mkt_ret_12`, `mkt_disp` | 4 | 원래 값 |
| | | **합계** | **79** | |

- 거시 5개와 `net_issue_12`는 042 판정에 따라 넣지 않는다. 뉴스 feature도 쓰지 않는다.
- 수급 약어: `ind` 개인, `inst` 기관합계, `pen` 연기금, `fin` 금융투자, `insu` 보험, `trust` 투신, `pe` 사모, `bank` 은행,
  `ofin` 기타금융, `ocorp` 기타법인, `ofor` 기타외국인, `for` 외국인. 정의는 `041_monthly_ridge_xgb/README.md` 참고.

## 구현 메모

- `flow_<k>_1`과 같은 분자·분모(순매수대금 ÷ 같은 달 시가총액)를 쓰므로, 새 feature의 단독 IC를 기존 `flow_1`과 바로 비교할 수 있다.
- 새 feature는 feature 목록(`feat_cols`)과 분리해 만들어서 결측 플래그 35개의 구성이 A와 정확히 같다(`assert`로 79개 확인).
- 중간 결과는 모두 마지막에 한 번에 저장한다(실행 시간이 짧다고 예상).

## 산출물 (`outputs/`)

- `summary.csv`: 시리즈별 IC 지표·롱숏, `ic_by_year.csv`, `ic_by_regime.csv`, `ic_monthly.csv`, `hparams.csv`(연도별 트리 수·검증 IC)
- `judgments.csv`: B·C vs A 판정(차이, NW t, 두 구간, 급등달, 통과 여부)
- `univariate_ic.csv`: 12개 유형 × 3개 정의의 단독 IC
- `new_feature_importance.csv`: B·C 신규 feature gain

## 실행

프로젝트 루트에서(48 실험보다 훨씬 짧을 것으로 예상, 약 10분 안팎 — 추정치):

```bash
uv run python members/wooooooooook/049_flow_acceleration/flow-acceleration.py | tee members/wooooooooook/049_flow_acceleration/run.log
```

## 결과

(실행 후 작성)
