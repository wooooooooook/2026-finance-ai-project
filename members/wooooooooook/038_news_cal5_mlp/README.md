# 038_news_cal5_mlp

035의 임베딩 MLP 방식(`--news mlp`)을 복제해 **뉴스 집계 창만 최근 5달력일**로 바꾼 실험. 약한 baseline에 뉴스
임베딩 MLP 점수와 기사 수를 더했을 때 1·5·21거래일 예측의 증분 Rank IC가 나타나는지 확인한다. 감성 feature
방식은 넣지 않는다.

**035의 5거래일·4달력일 결과를 본 뒤에 추가한 세 번째 창이다.** 평가 구간(CV 2009~2021)도 반복해서 쓴 구간이다.
세 창의 결과를 모두 보고하고, 가장 좋은 창을 골라 주 결과로 삼지 않는다.

## 035와 다른 것: 뉴스 집계 창

거래일 t의 뉴스 feature는 **기사 날짜가 t−5 ~ t−1(달력일 5일)** 인 기사로 만든다. t일 당일 기사는 쓰지 않고,
주말·휴일도 달력일로 센다. 예: 휴일이 없는 주의 수요일은 지난 금·토·일·월·화의 기사를 쓴다. 긴 연휴 뒤에는 연휴
앞부분의 기사가 빠질 수 있다. 2001년 첫 며칠은 창이 짧다.

| 실험 | 창 | 뉴스가 있는 행(035 공통 표본) |
|---|---|---|
| 035 `--news mlp` | 최근 5거래일(그 사이의 비거래일 포함, 휴일이 없으면 달력 약 7일) | 31.0% |
| 035 `--window cal4` | 4달력일 | 23.7% |
| 038 | 5달력일 | 실행 후 기록 |

030이 저장한 `emb_day/`(기사 날짜·종목별 임베딩 평균과 기사 수)를 `agg` 단계가 기사 수로 가중해 평균한다.
**임베딩은 다시 계산하지 않는다.** `news_cnt`의 분모는 같은 창의 전체 기사 수다.

## 035와 같은 것

- **baseline(약한 5개):** `beta_252`, `log_mcap`, `mom_12_1`, `rev_21`, `vol_60`. 정의는 035 README 참고.
- **타깃:** t 종가 → t+h 종가의 누적 수익률의 날짜별 순위(`pct rank − 0.5`), h = 1, 5, 21.
- **표본:** 세 타깃이 모두 있는 행(3,536,034행, 035와 다르면 중단).
- **MLP:** `768 → 8 → 8 → 1`(ReLU, 입력 dropout 0.2), AdamW(lr 1e-3, weight decay 1e-2), 배치 2048, 5 epoch,
  시드 5개 평균. 예측 기간마다 따로 학습하고, y년의 점수는 y의 첫 거래일까지 21일 타깃이 확정된 행(그 전까지
  누적)으로 학습한 MLP로만 만든다. 결과를 보고 바꾸지 않는다.
- **XGBoost:** 500트리·깊이 4·학습률 0.05·시드 42, 처음부터 누적하는 walk-forward, CV 2009~2021, 학습 경계
  `i + 21 ≤ s`.
- **placebo는 없다.** test 구간(2022~2025)은 쓰지 않는다.

## 비교하는 모델

| 모델 | XGBoost 입력 |
|---|---|
| `weak` | 약한 baseline 5개 |
| `weak_news` | 5개 + `news_cnt` + `news_mlp`(그날 뉴스가 있는 종목 안의 MLP 점수 순위) = 7개 |

예측 기간마다 두 모델이 있으므로 비교하는 모델 구성은 **2 × 3 = 6개**다. 평가 연도마다 따로 학습해 XGBoost는
`6 × 13 = 78회`, MLP는 `기간 3 × 연도 20 × 시드 5 = 300회` 학습한다.

## 판정 기준 (038 결과를 보기 전에 정함, 035와 동일)

날짜별 `Δ = IC(weak_news) − IC(weak)`를 쓴다.

1. **기간별 증분:** Δ의 Newey-West t(lag 42) ≥ 2.0이면 "증분 있음". lag 21·63의 t와 월평균 t도 보고한다.
2. **기간 차이:** `Δ(h=1) − Δ(h=21)`의 Newey-West t ≥ 2.0이면 "1일 증분이 21일보다 크다".
3. **창 비교(보조, 판정에 쓰지 않음):** 같은 날짜의 `IC(038) − IC(035)`를 5거래일 창과 4달력일 창 각각에 대해
   Newey-West t로 본다. 창의 우열은 baseline 대비 t의 크기가 아니라 이 직접 비교로 본다.

## 해석의 한계

035 README의 한계가 그대로 적용된다. 특히 다음을 주의한다.

- placebo가 없고 임베딩에 회사명·업종 정보가 있어, 증분이 **기사 내용 때문인지 종목 특성이나 기사 수 때문인지
  구분하지 못한다.** 약한 baseline 대비 결과이며 최종 모델의 개선이 아니다.
- 세 창은 대부분의 기사를 공유하므로 결과가 비슷해도 **독립적인 재확인이 아니다.**
- 창을 바꾸면 길이뿐 아니라 뉴스가 있는 행과 요일별 기사 구성도 바뀐다. 창 사이의 차이를 "뉴스가 희석된다"는
  증거로 해석하지 않는다.
- 공통 표본은 앞으로 21일의 타깃이 있어야 한다는 미래 조건으로 정해진다.

## 단계와 출력

| 단계 | 내용 | 출력 |
|---|---|---|
| `feature` | `beta_252`, `vol_60`, 기간별 타깃, 공통 표본 (035와 같은 계산) | `features/features.npz` |
| `agg` | 최근 5달력일 평균 임베딩 | `features/cal5_emb.npy`, `cal5_index.csv.gz`, `cal5_totals.csv` |
| `mlp` | 예측 기간 × 연도별 MLP 점수. 이어서 실행 가능 | `features/mlp_scores/`, `results/mlp_alone_ic.csv` |
| `cv` | XGBoost 78회, 행 단위 예측값 저장. 이어서 실행 가능 | `results/folds/`, `results/preds/`, `results/cv_daily.csv` |
| `report` | 증분, 기간 차이, 034·035와 비교, 그래프 | `results/summary.csv`, `differences.csv`, `yearly.csv`, `comparison_034.csv`, `comparison_035_mlp_td5.csv`, `comparison_035_mlp_cal4.csv`, `images/cv_monthly_h1.png`·`h5`·`h21` |

`images/delta_vs_034.png`도 만들어지지만, 034의 칸은 **감성 feature** 결과라 보고서에는 쓰지 않는다.

필요한 입력: 026의 `features/panel.npz`, 030의 `features/emb_day/`·`news_days.csv`.

## 실행법

```bash
tmux new -s exp038
mkdir -p members/wooooooooook/038_news_cal5_mlp/logs
uv run python members/wooooooooook/038_news_cal5_mlp/news_cal5_mlp.py 2>&1 | tee members/wooooooooook/038_news_cal5_mlp/logs/run.log
```

분리: `Ctrl+b d` / 재접속: `tmux attach -t exp038`

## 결과

아직 실행 안 함.
