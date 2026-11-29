# 024_news_sent_daily_freeze

023(일별 뉴스 감성)은 뉴스를 넣은 모델 전체를 처음부터 다시 학습했다. 여기서는 **baseline을 고정(freeze)하고,
뉴스 feature 4개로는 baseline이 틀린 부분만 추가 학습**했을 때 일별 Rank IC가 오르는지 확인한다.
023 결과를 본 뒤에 추가한 분석이다.

## 023과 같은 것

데이터(2001~2021), 전처리, 타깃(다음 거래일 수익률의 날짜별 순위), baseline 31개, 뉴스 feature 4개,
`v2` 매칭, 뉴스 시점(d일 기사는 d보다 뒤인 첫 거래일에 배정), XGBoost 하이퍼파라미터(500트리·깊이 4·
학습률 0.05·시드 42), 평가 연도 2009~2021. 정의는 023 README 참고.

## 023과 다른 것

**placebo는 돌리지 않는다.** 학습 방식은 2단계다.

| 단계 | 입력 | 타깃 | 학습 구간 |
|---|---|---|---|
| 1. baseline | 31개 | 날짜별 순위 | 연도 y 예측용은 2001 ~ y−1 |
| 2. 뉴스 보정 | **뉴스 4개만** | 순위 − 1단계 예측(잔차) | 평가 연도 y에 대해 2002 ~ y−1 |

최종 예측 = 1단계 예측 + 2단계 보정값. 2단계는 1단계 모델을 바꾸지 않는다.

- **2단계 학습의 잔차는 out-of-sample 예측으로 만든다.** 2002~2021의 각 연도를 그 직전 연도까지로 학습한
  baseline으로 예측한다. baseline이 학습한 행의 예측을 쓰면 잔차가 평가 때와 다른 성격이 되기 때문이다.
  앞선 학습 데이터가 없는 2001년은 2단계 학습에서 빠진다. 잔차를 만든 baseline은 연도마다 다르고,
  이른 연도일수록 학습 데이터가 적다.
- **2단계에 baseline 예측값이나 baseline feature를 넣지 않는다.** 넣으면 뉴스와 무관하게 baseline을 다시
  보정할 수 있는데, placebo가 없어 그 몫을 구분할 수 없다. 대신 보정값은 뉴스 값만으로 정해지므로,
  baseline feature와 뉴스의 상호작용은 학습하지 못한다.
- 기사가 없는 행은 뉴스 값이 모두 같아(`news_cnt` 0, 확률 NaN), 같은 날 같은 보정값을 받는다. 이 종목들
  사이의 순서는 baseline과 같다(보정값은 fold 안에서 날짜와 무관하게 동일).

## 채택 기준 (결과를 보기 전에 정함)

일별 IC를 월평균한 뒤, **baseline 대비 월평균 ΔIC의 paired t ≥ 2.0**이면 "뉴스 보정의 증분 효과가 있다"고 본다.

- 023의 기준과 달리 placebo 조건이 없어, 2단계를 덧붙이는 것 자체의 영향과 "종목에 맞게 연결한 뉴스"의
  효과를 분리해 확인하지 못한다. 023보다 통과 조건이 느슨하다.
- 2009~2021은 020~023에서도 본 CV 구간이다. 통과해도 확정으로 보지 않는다.

## 단계와 출력

| 단계 | 내용 | 출력 |
|---|---|---|
| `panel` | 일별 baseline 패널 | `features/panel.npz` |
| `news` | 종목×거래일 뉴스 집계 | `features/news_daily.csv.gz`, `news_day_totals.csv` |
| `cv` | 1단계 20회(2002~2021, 연도 단위 캐시) + 2단계 13회 | `features/base_pred/`, `results/cv_daily.csv` |
| `report` | 요약·플롯 | `results/summary.csv`, `yearly.csv`, `cv_monthly.csv`, `images/cv_monthly.png`, `cv_yearly.png` |

baseline CV IC는 023의 0.09501과 비교해 재현을 확인한다(같은 장치로 학습한 경우).
코드의 패널 정의나 모델 설정을 바꾸면 `features/`를 지우고 다시 실행해야 한다.

## 실행법

021의 감성 확률(`features/sent/`)이 필요하다.

```bash
tmux new -s exp024
mkdir -p members/wooooooooook/024_news_sent_daily_freeze/logs
uv run python members/wooooooooook/024_news_sent_daily_freeze/news_sent_daily_freeze.py 2>&1 | tee members/wooooooooook/024_news_sent_daily_freeze/logs/run.log
```

분리: `Ctrl+b d` / 재접속: `tmux attach -t exp024`

## 결과

아직 실행 안 함.
