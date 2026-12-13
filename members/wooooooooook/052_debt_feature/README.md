# 052_debt_feature — 부채 feature 추가 효과 (임시 점검)

> 상태: **실행 완료** (2026-12-13). 판정: **미채택 — 최종 모델은 44개 유지**. 보고서의 "검토했으나 채택하지 않은 feature" 근거로 남긴다.
> 코드: `debt-feature.py` 하나(043 코드를 import하지 않고 복사해 결측 플래그·Ridge를 뺀 형태로 수정).

## 목적
기준 44개 feature에 부채 feature 3개를 더하면 개발 구간(2009~2021) 표본외 IC가 오르는지 본다.

## 신규 feature (분기 부채 → 공시 반영 가능 월부터 사용)
`debt_raw.csv`의 분기 값을 `usable_from_ym`(최초 공시일 기준, `raw/debt_disclosure/debt_disclosure_dates.csv`)
월부터 쓰고, 다음 공시 전까지 최대 12개월 이어 쓴다. 분기말 기준으로 붙이지 않는다(미래 정보 누출 방지).

| 이름 | 정의 |
|---|---|
| `lev_assets` | 부채총계 ÷ 부채및자본총계 (자본잠식이어도 값이 정상 범위) |
| `lev_chg4` | `lev_assets` − 같은 분기 전년 `lev_assets` |
| `neg_equity` | 자본총계 ≤ 0이면 1 |

부채비율(%)은 자본잠식 종목에서 음수·극단값이라 쓰지 않았다(PREPROCESSING.md). 매월 순위 변환, 결측은 NaN 그대로.

## 변형 (043과 같은 walk-forward: 2009~2021, 확장 창, 1년마다 재학습, 직전 2년 검증, XGBoost만)
| 변형 | 입력 | feature 수 |
|---|---|---|
| A `base` | 043 D와 같은 입력 | 44 |
| B `debt` | A + 부채 3개 | 47 |

## 판정
B − A 월별 IC 차이 평균 > 0 **그리고** NW t ≥ 2.0이면 채택 후보. 시드 잡음(약 0.001) 이내면 미채택.

## 모델 입력 feature 전체 목록
| # | 그룹 | 컬럼 | 개수 | 변환 | A | B |
|---|---|---|---|---|---|---|
| 1 | 가격 | `rev_1`, `mom_12_2`, `vol_12`, `log_mcap`, `log_price` | 5 | 매월 순위 | O | O |
| 2 | 거래 | `turnover_1`, `abn_turnover`, `illiq` | 3 | 〃 | O | O |
| 3 | 외국인 보유 | `fh_ratio`, `fh_d1`, `fh_d3` | 3 | 〃 | O | O |
| 4 | 수급 1개월 | `flow_<k>_1` (k = ind, inst, pen, fin, insu, trust, pe, bank, ofin, ocorp, ofor, for) | 12 | 〃 | O | O |
| 5 | 수급 3개월 | `flow_<k>_3` (같은 12개 유형) | 12 | 〃 | O | O |
| 6 | 펀더멘털 | `bm`, `ep`, `eps_pos`, `div_yield` | 4 | 〃 | O | O |
| 7 | 달력 | `is_jan` | 1 | 0/1 | O | O |
| 8 | 시장 상태 | `mkt_ret_1`, `mkt_ret_3`, `mkt_ret_12`, `mkt_disp` | 4 | 원래 값 | O | O |
| 9 | **신규: 부채** | `lev_assets`, `lev_chg4`, `neg_equity` | 3 | 매월 순위 | | O |
| | | **합계** | | | **44** | **47** |

## 실행
```bash
uv run python members/wooooooooook/052_debt_feature/debt-feature.py | tee members/wooooooooook/052_debt_feature/run.log
```
산출물: `outputs/summary.csv`, `ic_by_regime.csv`, `judgments.csv`, `ic_monthly.csv`, `hparams.csv`, `new_feature_importance.csv`.
A의 IC가 043 D(0.1223)와 일치하는지 로그에 출력한다.

## 결과 (2026-12-13 실행, 표본외 라벨 2009-01 ~ 2021-12, 156개월, 로그 `run.log`)

A 재현: IC 0.1223 (043 D와 일치).

| 시리즈 | feature | IC | NW t | IC_IR | 적중률 | 롱숏(월) |
|---|---|---|---|---|---|---|
| A `base` | 44 | 0.1223 | 14.1 | 1.14 | 88.5% | 2.97% |
| B `debt` | 47 | 0.1237 | 14.9 | 1.17 | 87.8% | 3.14% |

- B − A = **+0.0013 (NW t 0.95)** → 기준(NW t ≥ 2) 미달, 시드 잡음(약 0.001) 수준. **미채택**.
- 연도별로 B가 앞선 해는 13년 중 9년이지만 크기가 들쭉날쭉하다(2015 +0.012, 2011 −0.009, 2019 −0.008).
- 국면별 IC (A → B): 상승달 0.0884 → 0.0905, 하락달 0.1737 → 0.1740, 급등달 0.1061 → 0.1088, 1월 0.0633 → 0.0588.
- 부채 feature gain 순위(2021 학습 모델, 47개 중): `neg_equity` 12위, `lev_assets` 15위, `lev_chg4` 24위.
- 평가 구간 결측률: `lev_assets` 0.4%, `lev_chg4` 1.2%, `neg_equity` 0.4%. 공시일(`usable_from_ym`) 기준으로 붙여 미래 정보 누출은 없다.
- 해석: 부채 정보가 이미 변동성·시가총액·가치(`bm`)와 겹쳐 증분이 작은 것으로 보인다(미확인).
