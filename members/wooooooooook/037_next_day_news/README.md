# 037_next_day_news

**다음 거래일 수익률 순위 예측에서, 최근 4달력일 기사의 임베딩 MLP 점수와 기사 수가 baseline에 증분 Rank IC를
주는가?** 035에서 예측 기간 3개·뉴스 표현 3개·창 2개로 늘어난 설계를 단순화한 **최종 설계**다. 020~036의 결과를
본 뒤에 만들었고, 평가 구간은 그 실험들에서 반복해서 쓴 CV 2009~2021이다. 결과가 좋아도 확정으로 보지 않는다.

## 고정한 설계

| 항목 | 내용 |
|---|---|
| 예측 대상 | 다음 거래일 수익률(t 종가 → t+1 종가)의 날짜별 순위(`pct rank − 0.5`). h=1 하나만 |
| 뉴스 입력 | 거래일 t의 **기사 날짜가 t−4 ~ t−1인 기사**(달력일 4일, 당일 제외, 주말·휴일 포함). 기사 수로 가중한 평균 |
| 뉴스 feature | 아래 MLP 점수와 `news_cnt`, 2개 |
| 학습 구간 | **직전 10년만.** 평가 연도 Y의 XGBoost와 MLP는 Y−10년 1월 ~ Y−1년 12월 중 첫 평가일까지 타깃이 확정된 행으로 학습. 2001년 이전 자료가 없어 2009~2011년은 10년보다 짧다 |
| CV | 평가 연도 2009~2021(13개). test 구간(2022~2025)은 쓰지 않는다 |
| XGBoost | 500트리, 깊이 4, 학습률 0.05, 시드 42 (034·035와 동일) |

- **임베딩:** `kakaobank/kf-deberta-base`(인코더 고정)의 기사별 토큰 평균을 종목×거래일로 모은 768차원 벡터. 035의
  `--news mlp --window cal4`가 만든 저장 결과(`cal4_emb.npy`)를 읽는다. 임베딩을 다시 계산하지 않는다.
- **MLP:** `768 → 8 → 8 → 1`(ReLU, 입력 dropout 0.2). 입력은 학습 구간의 평균·표준편차로 표준화하고 출력은 다음 거래일
  수익률 순위다. AdamW(lr 1e-3, weight decay 1e-2), 배치 2048, 5 epoch, 시드 5개 평균, MSE. 결과를 보고 바꾸지
  않는다. 평가 연도마다 직전 10년의 **뉴스가 있는 행**으로 학습하므로 XGBoost가 학습하는 과거 점수도 모두
  out-of-sample이다(2001년은 점수가 없어 NaN).
- **XGBoost 입력의 뉴스 열:** `news_cnt` = `log(1 + 창의 기사 수 / 같은 창의 전체 기사 수 × 10000)`(기사가 없으면
  0)와 `news_mlp` = 그날 뉴스가 있는 종목 안의 MLP 점수 순위(`pct rank − 0.5`, 뉴스가 없으면 결측).
- **학습 표본:** 026 패널에서 다음 거래일 수익률이 있는 모든 행(약 364만 행). 035의 "21일 타깃이 모두 있는 행만" 조건은
  쓰지 않으므로 035의 h=1 값과 정확히 같지 않다.
- **학습 경계:** 평가 연도의 첫 거래일 s에 `i + 1 ≤ s`인 행만 쓴다. 행 i의 타깃은 i+1일 종가에 확정된다.

## baseline

| 이름 | feature | 출처 |
|---|---|---|
| `weak` | `beta_252`, `log_mcap`, `mom_12_1`, `rev_21`, `vol_60` (5개) | 035와 같은 정의. `beta_252`·`vol_60`은 035의 저장 결과, 나머지는 026 패널의 같은 정의 변수 |
| `full` | 026 패널의 31개 | 034·026과 동일 |

두 baseline 모두 `base`(baseline만)와 `news`(baseline + 뉴스 feature 2개), placebo 20개를 학습한다.

## placebo

- **`cs` (기본, 판정에 사용):** 같은 날짜·같은 시총 3분위 안에서 뉴스 feature 2개(`news_cnt`, `news_mlp`)를 묶음째
  종목 사이에 섞는다(분포와 결측 패턴 유지). 20개.
- **`ts` (`--placebo both`일 때만, 보조):** **같은 종목**의 뉴스 feature를 다른 날짜로 옮긴다(종목별로 63~252거래일
  순환 이동). 종목 식별로 얻는 효과는 남기고 날짜에 맞는 뉴스 내용만 끊는다. `cs`는 점수와 종목의 연결을 모두 끊어
  "종목 특성의 효과"와 "그날 뉴스 내용의 효과"를 구분하지 못하는데, `ts`는 이 둘의 구분에 도움이 된다. 20개.

## 판정 기준 (037 결과를 보기 전에 정함)

baseline마다 날짜별 `Δ = IC(뉴스 모델) − IC(base)`를 쓴다. **Newey-West t(lag 42) ≥ 2.0이고 Δ가 `cs` placebo 20개의
Δ보다 모두 크면 "증분 효과가 있다"**고 본다. lag 21·63의 t와 월평균 t도 보고한다. `ts` placebo는 판정에 쓰지
않고 표로만 보고한다. 두 baseline을 각각 판정한다.

## 결과별 해석 (결과를 보기 전에 정함)

| 결과 | 해석 |
|---|---|
| 둘 다 통과 | 뉴스 임베딩 점수가 강한 baseline에서도 증분을 준다 (종목 특성 때문인지는 `ts` placebo로 보조 확인) |
| `weak`만 통과 | 약한 baseline의 빈자리를 메운 효과와 구분되지 않음 (전체 baseline에서는 확인하지 못함) |
| 둘 다 미통과 | 이 설정에서 증분 효과를 확인하지 못했다 (효과가 없다는 뜻은 아님) |
| 통과했으나 `ts` placebo가 뉴스 모델과 비슷 | 종목 식별(회사명·업종)에서 오는 효과일 가능성이 큼 |
| `weak` 미통과, `full` 통과 | 사전에 예상하지 않은 결과. 우연 가능성을 먼저 의심 |

## 해석의 한계

- **프로젝트 질문(월별 예측)과 다르다.** 다음 거래일 예측의 결과이며 월별 Rank IC의 개선은 확인하지 않았다.
- **임베딩에는 회사명·업종 정보가 있다.** MLP가 기사 내용이 아니라 종목의 고유한 수익률 경향을 학습했을 수 있다.
  `cs` placebo는 이를 구분하지 못한다.
- **MLP 점수는 우리 수익률로 학습한 값**이고, 뉴스가 있는 행에서만 학습한다(전체의 약 24%).
- 약한 baseline 대비 증분은 최종 모델의 개선이 아니다. 거래·유동성·수급 변수가 없는 baseline에서는 `news_cnt`가
  그 빈자리를 메울 수 있다.
- `full`에는 투자자별 거래 변수가 있어 일부 값이 장 마감 뒤 확정된다(023 README의 한계).
- 직전 10년만 쓰므로 2009~2011년은 학습 구간이 짧고 MLP도 데이터가 적다.
- KF-DeBERTa의 사전학습 데이터 기간이 공개되지 않았다.
- 2009~2021은 반복해서 쓴 CV 구간이다. 통과해도 test에서 확인하기 전까지 확정이 아니다.

## 단계와 출력

| 단계 | 내용 | 출력 |
|---|---|---|
| `mlp` | 평가 연도 2002~2021 × 시드 5개의 MLP 점수. 이어서 실행 가능 | `features/mlp_scores/`, `results/mlp_alone_ic.csv` |
| `cv` | baseline 2 × 모델(`base`, `news`, placebo 20[×2종류]) × 연도 13. 이어서 실행 가능 | `results/folds/`, `results/cv_daily.csv` |
| `report` | 증분, placebo 비교, 연도별, 그래프 | `results/summary.csv`, `yearly.csv`, `images/cv_monthly_weak.png`, `cv_monthly_full.png`(031과 같은 형식), `placebo_dist.png` |

필요한 입력: 026의 `features/panel.npz`, 035의 `features/features.npz`와 `cal4_*`. 학습 구간, MLP 설정, placebo 정의를
바꾸면 `features/`와 `results/`를 지우고 다시 실행해야 한다.

## 실행법

기본(`cs` placebo만):

```bash
tmux new -s exp037
mkdir -p members/wooooooooook/037_next_day_news/logs
uv run python members/wooooooooook/037_next_day_news/next_day_news.py 2>&1 | tee members/wooooooooook/037_next_day_news/logs/run.log
```

`ts` placebo까지(학습 횟수가 약 2배):

```bash
uv run python members/wooooooooook/037_next_day_news/next_day_news.py --placebo both 2>&1 | tee members/wooooooooook/037_next_day_news/logs/run_both.log
```

분리: `Ctrl+b d` / 재접속: `tmux attach -t exp037`

## 결과

아직 실행 안 함.
