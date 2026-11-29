# 025_news_sent_daily_interaction

024(baseline freeze, 2단계 입력은 뉴스 4개)는 baseline과 뉴스의 상호작용을 학습할 수 없다. 여기서는 **2단계에
baseline 점수(`base_rank`)를 함께 넣어 "baseline의 종합 평가 × 뉴스" 결합을 허용**했을 때, 뉴스가 일별 Rank IC를
높이는지 확인한다. 023·024 이후에 추가한 분석이다.

## 024와 같은 것

데이터(2001~2021), 전처리, 타깃, baseline 31개, 뉴스 feature 4개, 매칭, 뉴스 시점, XGBoost 하이퍼파라미터,
1단계 baseline(각 연도를 직전 연도까지 학습한 모델로 예측), 2단계 타깃(순위 − 1단계 예측)과 학습 구간
(2002 ~ 평가 직전 연도), 평가 연도 2009~2021. placebo는 돌리지 않는다. 정의는 023·024 README 참고.

## 비교 모델

| 모델 | 2단계 입력 | 목적 |
|---|---|---|
| `base` | 없음 | 기준 |
| `control` | `base_rank` | 뉴스 없이 2단계만 붙였을 때의 효과 |
| `news` | `base_rank` + 뉴스 4개 | 뉴스를 더한 효과 |

- `base_rank` = 1단계 예측의 날짜별 순위(`pct rank − 0.5`). 연도마다 baseline의 학습량이 달라 예측값 크기가
  다를 수 있어 순위를 쓴다. 최종 예측은 **원래 1단계 예측 + 2단계 보정값**이다.
- 2단계에 `base_rank`가 있으면 뉴스 없이도 baseline의 오차를 보정할 수 있으므로, 뉴스의 몫은
  `news − control`로 본다.

## 판정 기준 (025 결과를 보기 전에 정함)

일별 IC를 월평균한 뒤 paired t로 비교한다.

| 판정 | 조건 |
|---|---|
| 뉴스의 증분 효과 | `news − control`의 t ≥ 2.0 |
| 최종 모델에 쓸 근거 | 위 조건 + `news − base`의 t ≥ 2.0 |

`control − base`는 참고로만 보고한다.

## 해석의 한계

- `control`과 `news`는 입력 수가 달라, feature를 더하는 것 자체에서 생기는 우연한 변동까지는 통제하지 못한다.
  종목 사이에 뉴스를 섞는 placebo가 없어 "해당 종목에 맞게 연결한 뉴스"의 효과인지도 직접 확인하지 못한다.
- `news − control`이 양수여도 **뉴스의 단독 효과와 상호작용 효과는 분리되지 않는다.** 결과는 "baseline 점수와
  뉴스의 결합을 허용한 모델"의 성능으로 보고한다.
- 상호작용은 baseline의 종합 점수에 대해서만 허용된다. 개별 baseline feature와 뉴스의 상호작용은 보지 않는다.
- 2009~2021은 020~024에서도 사용한 CV 구간이다. 통과해도 확정으로 보지 않는다.

## 단계와 출력

| 단계 | 내용 | 출력 |
|---|---|---|
| `panel` | 일별 baseline 패널 | `features/panel.npz` |
| `news` | 종목×거래일 뉴스 집계 | `features/news_daily.csv.gz`, `news_day_totals.csv` |
| `cv` | 1단계 20회(연도 단위 캐시) + 2단계 26회(연도 13 × 모델 2) | `features/base_pred/`, `results/cv_daily.csv` |
| `report` | 요약·플롯 | `results/summary.csv`, `yearly.csv`, `cv_monthly.csv`, `images/cv_monthly.png`, `cv_yearly.png` |

그림의 아래 패널은 `news − control`이다. baseline CV IC는 023의 0.09501과 비교해 재현을 확인한다.
코드의 패널 정의나 모델 설정을 바꾸면 `features/`를 지우고 다시 실행해야 한다.

## 실행법

021의 감성 확률(`features/sent/`)이 필요하다.

```bash
tmux new -s exp025
mkdir -p members/wooooooooook/025_news_sent_daily_interaction/logs
uv run python members/wooooooooook/025_news_sent_daily_interaction/news_sent_daily_interaction.py 2>&1 | tee members/wooooooooook/025_news_sent_daily_interaction/logs/run.log
```

분리: `Ctrl+b d` / 재접속: `tmux attach -t exp025`

## 결과

아직 실행 안 함.
