# 030_news_kfdeberta_mlp_5d

029에서 **인코더만 SKT KoBERT를 `kakaobank/kf-deberta-base`(일반+금융 말뭉치 사전학습)로 바꾼** 실험. 인코더는
고정하고 작은 MLP만 학습한다. 027을 본 뒤, 029 결과를 보기 전에 설계했다.

## 029와 같은 것

데이터(2001~2021), 전처리, 타깃, baseline 31개, 매칭(`v2`), 뉴스 시점, 최근 5거래일 누적, 입력
`제목. 본문 앞 200자`(최대 256토큰), 기사 벡터 = 마지막 층 토큰 벡터의 평균(패딩 제외), MLP 구조·설정
(Dropout 0.2 → 32 → ReLU → Dropout 0.5 → 1, 5 epoch, 시드 5개 평균, 연도별 expanding window), XGBoost에
추가하는 feature(`news_mlp`, `news_cnt`), XGBoost 설정, CV 2009~2021, placebo 20개. 정의는 029 README 참고.

## 다른 것

- 인코더와 토크나이저(`AutoModel`, `AutoTokenizer`). 평균 풀링은 모델 카드의 지정이 아니라 029와 맞춘 설정이다.
- 임베딩 배치 크기 128(029는 256). 추론은 GPU에서 float16 autocast이고, 임베딩에 NaN/inf가 있으면 중단한다.
- 시작할 때 예시 문장의 토큰을 출력한다. `[CLS]`·`[SEP]`·`[PAD]`가 없거나 UNK가 나오거나, 본체 가중치가 일부
  빠지면 중단한다. 이 확인이 토크나이저의 정확성을 모두 보장하지는 않는다.

## 채택 기준 (030 결과를 보기 전에 정함, 029와 동일)

일별 IC를 월평균한 뒤 둘 다 만족할 때만 "뉴스의 증분 효과가 있다"고 본다.

1. baseline 대비 월평균 ΔIC의 paired t ≥ 2.0
2. 뉴스 모델의 ΔRank IC가 placebo 20개 전부보다 큼

`mlp_alone_ic`는 참고 진단이다. 029와 030을 둘 다 보고하고, 더 좋은 쪽만 골라 보고하지 않는다.

## 해석의 한계

- 029 README의 한계(회사 이름·업종 학습 가능성, 초기 연도의 적은 학습 데이터, 평균에 의한 희석, 여러 실험에
  사용한 CV 구간)가 그대로 적용된다.
- KF-DeBERTa 모델 카드에는 사전학습 데이터의 기간이 적혀 있지 않다. 평가 시점보다 뒤의 텍스트가 포함됐을 수
  있다.
- 모델 카드의 금융 벤치마크는 텍스트 분류 평가이며 수익률 예측 성능이 아니다.
- 029와의 차이에는 인코더뿐 아니라 토크나이저 차이도 포함된다.

## 단계와 출력

| 단계 | 내용 | 출력 |
|---|---|---|
| `panel` | 일별 baseline 패널 | `features/panel.npz` |
| `links` | 기사 ↔ 종목 연결 | `features/links.csv.gz`, `news_days.csv` |
| `check` | (지정할 때만) 20일치 기사로 로딩·토큰화·속도 확인, 전체 시간 추정 | 화면 출력 |
| `embed` | 연결 기사 전체 임베딩 → (기사 날짜, 종목)별 평균(float16). 날짜 단위로 이어서 실행 | `features/emb_day/` |
| `news` | 종목×거래일 5거래일 평균 임베딩 | `features/news_5d_emb.npy`, `news_5d_index.csv.gz`, `news_5d_totals.csv` |
| `mlp` | 20개 연도 × 시드 5개 학습 | `features/mlp_pred/`, `mlp_score.csv.gz` |
| `cv` | XGBoost 286회 | `results/folds/`, `results/cv_daily.csv` |
| `report` | 요약·플롯 | `results/summary.csv`, `yearly.csv`, `cv_monthly.csv`, `images/cv_monthly.png` |

임베딩이나 MLP 설정을 바꾸면 그 단계 이후의 `features/` 파일과 `results/folds/`를 지우고 다시 실행해야 한다.

## 실행법

처음 실행할 때 Hugging Face에서 모델을 내려받는다. 먼저 `check`로 동작과 임베딩 시간을 확인한 뒤 전체를 실행한다.

```bash
tmux new -s exp030
mkdir -p members/wooooooooook/030_news_kfdeberta_mlp_5d/logs
uv run python members/wooooooooook/030_news_kfdeberta_mlp_5d/news_kfdeberta_mlp_5d.py panel links check 2>&1 | tee members/wooooooooook/030_news_kfdeberta_mlp_5d/logs/check.log
uv run python members/wooooooooook/030_news_kfdeberta_mlp_5d/news_kfdeberta_mlp_5d.py 2>&1 | tee members/wooooooooook/030_news_kfdeberta_mlp_5d/logs/run.log
```

분리: `Ctrl+b d` / 재접속: `tmux attach -t exp030`

## 결과

CV 2009~2021(3,214거래일, 156개월). baseline CV IC는 029와 같다(월별 값 일치).
**채택 기준 두 가지를 모두 통과하지 못했다 → KF-DeBERTa MLP 점수와 기사 수의 증분 효과는 확인되지 않았다.**

IC·Δ는 일별 IC의 월평균을 다시 평균한 값이다.

| 항목 | 결과 |
|---|---|
| baseline / 뉴스 모델 IC | 0.09501 / 0.09493 |
| Δ (paired t) | −0.00009 (−0.37), 대략적인 95% 구간 −0.0005 ~ +0.0004 |
| placebo의 Δ | 평균 −0.00018, 범위 −0.00065 ~ +0.00012 |
| 뉴스 이상인 placebo | 20개 중 6개 (경험적 p = 0.33) |
| 뉴스 − placebo 평균 (t) | +0.00010 (0.59) |
| 뉴스가 있는 종목×거래일만의 Δ (t) | +0.00021 (0.76) |
| 개선된 월 / 연도 | 156개월 중 77개 / 13년 중 7년 |
| 최고 연도(2020)를 뺀 Δ | −0.00035 |
| `mlp_alone_ic` (t) | +0.0294 (15.7) |

![일별 Rank IC의 월평균과 baseline 대비 차이](images/cv_monthly.png)

- **MLP 점수 단독:** 뉴스가 있는 종목 안에서 수익률 순위와 양의 관계가 있었고, 2002~2021년의 연도별 일별 IC가
  모두 양수였다. 단독 IC에는 placebo 비교가 없고, 회사명·업종을 통해 종목의 특성을 학습했을 수 있어 뉴스
  내용의 효과로 해석하지 않는다.
- **증분 효과:** baseline에 추가한 모델은 개선되지 않았다. 뉴스 모델은 placebo 평균보다 약간 높지만 차이가
  뚜렷하지 않다.
- **2020년(사후 확인):** Δ +0.0032로 placebo 20개 중 19개보다 높았고 3·4월의 차이가 크다. 13개 연도를 본 뒤
  고른 해라 일반화하지 않는다.

### 029(KoBERT)와 비교 (결과를 본 뒤 추가)

| 항목 | 029 KoBERT | 030 KF-DeBERTa |
|---|---|---|
| `mlp_alone_ic` | 0.0273 | 0.0294 |
| baseline 대비 Δ | −0.00045 | −0.00009 |
| 뉴스 이상인 placebo | 18 / 20 | 6 / 20 |

- 월별 뉴스 모델 IC의 차이(030 − 029)는 평균 +0.00036(paired t 1.52)이고, 030이 높은 달은 156개월 중
  71개다.
- 평균 우위는 2017년(Δ가 029 −0.0055, 030 +0.0004)의 영향이 크며, 2017년을 빼면 사라진다.
- 030의 단독 IC는 2002~2021년 중 17개 연도에서 029보다 높았다(따로 검정하지 않음).
- 따라서 KF-DeBERTa가 KoBERT보다 낫다고 결론 내리지 않는다.
