# 022_news_sent_increment

최종 후보 baseline(017 flowmom, 31개 feature)에 **종목별 뉴스 감성 feature 4개**를 더했을 때 월별 Rank IC가
오르는지 확인한다. 020(9개 모델)의 후속으로, 모델을 하나로 줄이고 placebo를 여러 번 돌린다.

## 설정

- 모델 `xgb_rank_target`(500트리·깊이 4·학습률 0.05·시드 42), walk-forward CV 2009~2021(156개월). 2001~2021만 사용.
- baseline: 017 flowmom 31개(018과 같은 정의). CV IC가 017의 0.1089와 같아야 한다.
- 뉴스 모델: baseline + 4개

| feature | 정의 |
|---|---|
| `news_p_neg`, `news_p_neu`, `news_p_pos` | 종목×월에 연결된 기사의 부정·중립·긍정 확률 평균. 기사가 없으면 NaN |
| `news_cnt` | log1p(기사 수 / 그 달 전체 기사 수 × 1e4). 기사가 없으면 0 |

- 매칭은 `v2`(제목 ∪ 기관 태그, 3글자 이상, 뒤 경계, 바이라인·시황·나열 기사 제외).
  **`v1` 대신 `v2`를 고른 이유는 성능이 아니라 매칭 정밀도**: `v1`은 일반명사형 2글자 이름까지 잡아서 엉뚱한 기사의 감성이 섞인다.
- 감성 확률은 021의 날짜별 결과(`features/sent/`)를 데이터로 읽는다. 021의 score 단계가 2021-12-31까지 끝나 있어야 한다.
  날짜마다 확률 행 수와 필터링 기사 수가 같은지 확인하고, 다르면 중단한다.
- placebo 20개: 같은 달·같은 시총 3분위 안에서 뉴스 4개 열을 묶음째 종목 사이에 섞은 모델(시드만 다름).

## 채택 기준 (결과를 보기 전에 정함)

둘 다 만족할 때만 "뉴스의 증분 효과가 있다"고 본다.
1. baseline 대비 월별 paired t ≥ 2.0
2. 뉴스 모델의 ΔRank IC가 placebo 20개 전부보다 큼(경험적 p = 1/21 ≈ 0.048)

020에서 9개 모델 결과(감성 B 포함, 모두 기준 미달)를 이미 본 뒤의 후속 실험이라, 통과하더라도 test에서 확인하기 전까지는 확정으로 보지 않는다.
결과를 본 뒤에 baseline, 매칭 방식, feature 구성을 바꾸지 않는다.

## 출력

| 파일 | 내용 |
|---|---|
| `features/news_monthly.csv.gz`, `news_month_totals.csv`, `panel.csv.gz` | 종목×월 뉴스 집계, 월 전체 기사 수, baseline 패널 |
| `results/cv_monthly.csv` | 모델별(baseline, news, placebo 20) 월별 IC와 뉴스 있는 종목만의 IC |
| `results/summary.csv` | Δ, t, 개선된 월·연도, 최고 연도를 뺀 Δ, placebo 분포·경험적 p, 부분 표본, 통과 여부 |
| `results/yearly.csv` | 연도별 baseline·news·placebo 평균 IC |
| `images/cv_monthly.png` | 월별 IC(두 모델)와 월별 차이 |
| `images/cv_yearly.png` | 연도별 IC와 연도별 차이 |
| `images/placebo_dist.png` | placebo 20개의 Δ 분포와 뉴스 모델의 위치 |

## 결과

아직 실행 안 함.
