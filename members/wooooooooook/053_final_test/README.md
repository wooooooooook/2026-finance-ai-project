# 053_final_test — 최종 모델: 2022~2025 자체 테스트 (48개월)

> 상태: **코드 작성 완료, 실행 전.** 코드: `final-test.py` 하나. 이 실험은 **한 번만** 실행하고, 결과를 보고 모델·설정을 바꾸지 않는다.

## 목적
개발 구간(2001~2021)에서 고른 고정 모델로 2022-01~2025-12 48개월 예측(`predictions_self_test.csv`)을 만들고
월별 Rank IC를 계산한다(목표 0.06 이상). 마지막 예측은 2025-11 말 feature로 2025-12 수익률을 예측하는 것이다.
2026-01~06 forward 예측은 `054_forward_2026`에서 따로 만든다.

## 고정한 모델 (개발 구간 실험으로 확정, 이 실험에서 다시 고르지 않음)
| 항목 | 값 | 근거 |
|---|---|---|
| 모델 | XGBoost (회귀, `reg:squarederror`) | 041: Ridge보다 IC 높음 |
| 입력 | feature 44개 (아래 목록), 결측은 NaN 그대로 | 043: 1월 표시 + 시장 상태 채택 |
| 깊이·학습률 | 5, 0.05 (subsample 0.8, colsample 0.8, min_child_weight 100) | 049/051: 매년 재선택이 고정보다 낫지 않음 |
| 학습 창 | 확장 창(2001-02부터) | 047: 롤링 창이 낫지 않음 |
| 트리 수 | 연도마다 직전 2년 검증 + 조기 종료 100라운드(최대 3000) | |
| 재학습 | 평가 연도 Y마다 라벨 ≤ (Y-1)년 12월로 재학습 | |
| 난수 시드 | 42 고정 (`random_state=42`), 단일 모델 | 재현성 |
| 라벨 | 다음 달 수정 월수익률의 월별 횡단면 순위 [-0.5, 0.5] | |

## 미래정보 차단
- 목표 월 lm의 입력은 직전 달(t = lm − 1) 말까지의 값이다. `ym < lm`을 코드에서 확인한다.
- 학습 라벨은 목표 연도 직전 12월까지. 학습 라벨 월 ≤ 예측 월 − 1을 코드에서 확인한다.
- 월별 순위 변환은 같은 달 횡단면 안에서만 한다(다른 달 정보 사용 없음).
- 이 실험은 2025-12까지의 데이터만 읽는다(2026년 파일은 읽지 않음).

## 모델 입력 feature 전체 목록 (44개)
| # | 그룹 | 컬럼 | 개수 | 변환 |
|---|---|---|---|---|
| 1 | 가격 | `rev_1`, `mom_12_2`, `vol_12`, `log_mcap`, `log_price` | 5 | 매월 순위 [-0.5, 0.5] |
| 2 | 거래 | `turnover_1`, `abn_turnover`, `illiq` | 3 | 〃 |
| 3 | 외국인 보유 | `fh_ratio`, `fh_d1`, `fh_d3` | 3 | 〃 |
| 4 | 수급 1개월 | `flow_<k>_1` (k = ind, inst, pen, fin, insu, trust, pe, bank, ofin, ocorp, ofor, for) | 12 | 〃 |
| 5 | 수급 3개월 | `flow_<k>_3` (같은 12개 유형) | 12 | 〃 |
| 6 | 펀더멘털 | `bm`, `ep`, `eps_pos`, `div_yield` | 4 | 〃 |
| 7 | 달력 | `is_jan` (t가 12월이면 1) | 1 | 0/1 |
| 8 | 시장 상태 | `mkt_ret_1`, `mkt_ret_3`, `mkt_ret_12`, `mkt_disp` | 4 | 원래 값 |
| | | **합계** | **44** | |

## 실행
프로젝트 루트에서:
```bash
uv run python members/wooooooooook/053_final_test/final-test.py | tee members/wooooooooook/053_final_test/run.log
```

## 산출물 (`outputs/`)
- `predictions_self_test.csv`: 2022-01~2025-12, 열 `month, ticker, prediction`
- `ic_monthly.csv`: 월별 Rank IC(참고), `hparams.csv`: 연도·시드별 트리 수
