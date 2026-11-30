# 027_news_kobert_pca_5d

026에서 **뉴스 감성 확률 3개를 SKT KoBERT 임베딩의 PCA 8차원으로 바꾼** 실험. 감성 판정을 거치지 않고
기사 내용의 벡터를 직접 feature로 넣었을 때 일별 Rank IC가 오르는지 확인한다. 020~026 이후에 추가한 분석이다.

## 026과 같은 것

데이터(2001~2021), 전처리, 타깃(다음 거래일 수익률), baseline 31개, 매칭(`v2`), 뉴스 시점(당일 기사는 쓰지
않음), 최근 5거래일 누적(t 포함, 기사 단위 평균), `news_cnt`, XGBoost 설정과 전체 재학습, walk-forward CV
2009~2021, placebo 20개. 정의는 023·026 README 참고.

## 뉴스 임베딩

1. 입력: `제목. 본문 앞 200자`, 최대 256토큰.
2. 모델: `skt/kobert-base-v1`(사전학습 모델 그대로, **추가학습 없음**). 기사 벡터는 마지막 층 토큰 벡터의
   평균(패딩 제외, `[CLS]`·`[SEP]` 포함) 768차원.
3. PCA 768 → 8: **2001~2008년** 연결 기사에서 연도당 최대 5,000건을 고정 시드로 뽑아 한 번 학습하고,
   전 기간에 고정해서 적용한다. 첫 CV 연도(2009) 이후의 기사는 PCA 학습에 쓰지 않는다.
4. 종목×거래일: 최근 5거래일 연결 기사의 PCA 좌표 평균. PCA는 선형 변환이라 "임베딩을 평균한 뒤 PCA"와 같다.

| 뉴스 feature (9개) | 정의 |
|---|---|
| `news_pc1` ~ `news_pc8` | 위의 5거래일 평균 좌표. 기사가 없으면 NaN |
| `news_cnt` | log1p(5거래일 기사 수 / 같은 기간 전체 기사 수 × 1e4). 기사가 없으면 0 |

### 토크나이저

SKT의 `KoBERTTokenizer`는 `XLNetTokenizer`를 상속하는데, 설치된 transformers 5.x에서의 동작을 확인하지 않아
저장소의 `spiece.model`을 `sentencepiece`로 직접 읽는다. 원본의 공백 정리와 "숫자 뒤 쉼표 분리"는 옮겼고,
악센트 제거는 옮기지 않았다. 실행할 때 SKTBrain/KoBERT README 예시 문장의 토큰 id가 일치하는지 확인하고
다르면 중단한다. 예시 한 문장의 확인이므로 모든 입력에서 원본과 같다는 보장은 아니다.

## 채택 기준 (027 결과를 보기 전에 정함, 023·026과 동일)

일별 IC를 월평균한 뒤 둘 다 만족할 때만 "뉴스의 증분 효과가 있다"고 본다.

1. baseline 대비 월평균 ΔIC의 paired t ≥ 2.0
2. 뉴스 모델의 ΔRank IC가 placebo 20개 전부보다 큼

## 해석의 한계

- 026과는 **임베딩 모델(KR-FinBert-SC → KoBERT)과 뉴스 표현(감성 확률 → 임베딩)이 함께 바뀐다.** 두 결과의
  차이가 어느 쪽 때문인지는 구분할 수 없다.
- KoBERT는 한국어 사전학습 모델이라 학습에 쓰인 텍스트에 평가 시점보다 뒤의 자료가 포함됐을 수 있다.
- PCA는 분산이 큰 방향을 남길 뿐이라, 8개 축이 수익률과 관련 있는 내용을 담는다는 보장은 없다.
- 2009~2021은 020~026에서도 사용한 CV 구간이다. 통과해도 확정으로 보지 않는다. 023 README의 한계도 적용된다.

## 단계와 출력

| 단계 | 내용 | 출력 |
|---|---|---|
| `panel` | 일별 baseline 패널 | `features/panel.npz` |
| `links` | 기사 ↔ 종목 연결 | `features/links.csv.gz`, `news_days.csv` |
| `pca` | 표본 임베딩 + PCA 학습(설명 분산 비율 출력) | `features/pca.npz` |
| `embed` | 연결 기사 전체 임베딩 → 8차원. 768차원 벡터는 저장하지 않음. 날짜 단위로 이어서 실행 | `features/emb_pca/` |
| `news` | 종목×거래일 5거래일 평균 | `features/news_5d.csv.gz`, `news_5d_totals.csv` |
| `cv` | 연도 13개 × 모델 22개 = 286회 학습. 이어서 실행 가능 | `results/folds/`, `results/cv_daily.csv` |
| `report` | 요약·플롯 | `results/summary.csv`, `yearly.csv`, `cv_monthly.csv`, `images/cv_monthly.png` |

PCA 설정이나 임베딩 방식을 바꾸면 `features/pca.npz`, `features/emb_pca/`, `features/news_5d*`,
`results/folds/`를 지우고 다시 실행해야 한다.

## 실행법

`sentencepiece`가 필요하다. 처음 실행할 때 Hugging Face에서 KoBERT를 내려받는다.

```bash
uv pip install sentencepiece
tmux new -s exp027
mkdir -p members/wooooooooook/027_news_kobert_pca_5d/logs
uv run python members/wooooooooook/027_news_kobert_pca_5d/news_kobert_pca_5d.py panel links pca 2>&1 | tee members/wooooooooook/027_news_kobert_pca_5d/logs/prepare.log
uv run python members/wooooooooook/027_news_kobert_pca_5d/news_kobert_pca_5d.py 2>&1 | tee members/wooooooooook/027_news_kobert_pca_5d/logs/run.log
```

분리: `Ctrl+b d` / 재접속: `tmux attach -t exp027`

## 결과

아직 실행 안 함.
