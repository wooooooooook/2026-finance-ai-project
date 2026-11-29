# 026_news_sent_daily_5d

023(일별 뉴스 감성)에서 **뉴스 집계 방식만 "최근 5거래일 누적"으로 바꾼** 실험. 023은 직전 거래일 이후의
기사만 썼다. 뉴스의 영향이 하루보다 길게 남는지, 또 뉴스가 있는 종목이 늘어나면 일별 Rank IC가 오르는지
확인한다. 022~025와 선행연구(3·5일 뒤 수익률)를 본 뒤에 추가한 분석이다. 타깃은 023과 같은 다음 거래일
수익률이다.

## 023과 같은 것

데이터(2001~2021), 전처리, 타깃, baseline 31개, 매칭(`v2`), 뉴스 시점(d일 기사는 d보다 뒤인 첫 거래일에
배정, 당일 기사는 쓰지 않음), 감성 확률(021의 KR-FinBert-SC 결과, 768차원 임베딩이 아니라 확률 3개),
XGBoost 설정과 **전체 재학습**(freeze 없음), walk-forward CV 2009~2021, placebo 20개. 정의는 023 README 참고.

## 023과 다른 것: 뉴스 feature 4개의 집계 범위

거래일 t의 feature는 **거래일 t−4 ~ t에 배정된 기사 전체**(t 포함 5거래일)로 만든다. 사이의 휴일 기사도
들어간다.

| feature | 정의 |
|---|---|
| `news_p_neg`, `news_p_neu`, `news_p_pos` | 5거래일치 기사의 확률 평균. 날짜별 평균의 평균이 아니라 **기사 단위 평균**. 기사가 없으면 NaN |
| `news_cnt` | log1p(5거래일 기사 수 / 같은 기간 전체 기사 수 × 1e4). 기사가 없으면 0 |

- 날짜에 따른 가중치는 두지 않는다(오래된 기사도 같은 비중). 기사가 많은 날이 평균에 더 크게 반영된다.
- 2001년의 첫 4거래일은 창이 5일보다 짧다.
- 한 기사가 최대 5개 거래일의 feature에 들어가므로 인접한 날의 뉴스 값은 서로 겹친다. 타깃(하루 수익률)은
  겹치지 않는다.

## 채택 기준 (026 결과를 보기 전에 정함, 023과 동일)

일별 IC를 월평균한 뒤 둘 다 만족할 때만 "뉴스의 증분 효과가 있다"고 본다.

1. baseline 대비 월평균 ΔIC의 paired t ≥ 2.0
2. 뉴스 모델의 ΔRank IC가 placebo 20개 전부보다 큼

2009~2021은 020~025에서도 사용한 CV 구간이다. 여러 설정을 시험한 뒤의 실험이므로, 통과해도 확정으로 보지
않는다. 한계는 023 README의 항목이 그대로 적용된다.

## 단계와 출력

| 단계 | 내용 | 출력 |
|---|---|---|
| `panel` | 일별 baseline 패널(023과 같은 정의) | `features/panel.npz` |
| `news` | 종목×거래일 5거래일 누적 뉴스 집계 | `features/news_5d.csv.gz`, `news_5d_totals.csv` |
| `cv` | 연도 13개 × 모델 22개 = 286회 학습. 연도×모델 단위로 저장해 이어서 실행 | `results/folds/`, `results/cv_daily.csv` |
| `report` | 요약·플롯 | `results/summary.csv`, `yearly.csv`, `cv_monthly.csv`, `images/cv_monthly.png` |
| `bench` | 가장 큰 fold의 baseline 학습 1회 시간 측정(지정할 때만) | 화면 출력 |

baseline은 023과 같으므로 baseline CV IC가 023의 0.09501과 같은지 확인한다(같은 장치로 학습한 경우).
코드의 패널·뉴스 정의를 바꾸면 `features/`와 `results/folds/`를 지우고 다시 실행해야 한다.

## 실행법

021의 감성 확률(`features/sent/`)이 필요하다.

```bash
tmux new -s exp026
mkdir -p members/wooooooooook/026_news_sent_daily_5d/logs
uv run python members/wooooooooook/026_news_sent_daily_5d/news_sent_daily_5d.py 2>&1 | tee members/wooooooooook/026_news_sent_daily_5d/logs/run.log
```

분리: `Ctrl+b d` / 재접속: `tmux attach -t exp026`

## 결과

아직 실행 안 함.
