# 031_news_korfinasc_sentiment

`kakaobank/kf-deberta-base`를 공개 라벨 데이터 KorFin-ASC로 파인튜닝해, 매칭된 (기사, 회사) 쌍마다 **그 회사에
대한** 감성을 판정한다. 기존 KR-FinBert-SC는 기사 전체에 점수 하나를 주고 회사를 입력받지 않는다. 021의 표본에서
기업과 무관한 강한 부정 판정을 봤고, 022~030의 결과를 본 뒤에 추가한 실험이다.

세 가지를 확인한다.

1. 라벨 데이터에서의 정확도(KR-FinBert-SC와 비교)
2. 일별 Rank IC의 증분: 026에서 **감성 확률의 출처만** 바꾼 비교
3. 감성 그룹별 초과수익률: 028에서 감성 점수만 바꾼 비교

## 파인튜닝

- 데이터: [`amphora/korfin-asc`](https://huggingface.co/datasets/amphora/korfin-asc)(CC-BY-SA-4.0), 8,818행.
  열은 `SRC`(문장), `ASPECT`(대상), `SENTIMENT`(`NEGATIVE`/`NEUTRAL`/`POSITIVE`). 데이터 카드의 설명은 실제 열
  이름과 다르다. 공개본에는 train/test 분할이 없다.
- **분할:** 같은 문장이 대상별로 여러 행이므로 **문장 단위**로 80% 학습 / 20% 평가(시드 42). 논문의 평가 세트와
  달라 논문 수치와 비교하지 않는다.
- 입력: `[CLS] 문장 [SEP] 대상 [SEP]`, 최대 256토큰(넘으면 문장 쪽을 자름).
- 학습: 인코더 전체와 3클래스 분류층. AdamW lr 2e-5, weight decay 0.01, 배치 32, 3 epoch, 선형 스케줄(warmup 10%),
  gradient clipping 1.0, bfloat16. **튜닝하지 않고, 평가 결과를 보고 바꾸지 않는다.** 검증 세트가 없어 마지막
  epoch의 모델을 쓴다. 뉴스 판정에도 80%로 학습한 이 모델을 그대로 쓴다.

| 평가 부분집합 | 의미 |
|---|---|
| `all`, `single_ent`, `multi_ent` | 전체, 데이터의 `TYPE`별 |
| `mixed_label` | 한 문장 안에서 대상에 따라 정답이 다른 행. 회사를 구분하지 못하면 모두 맞힐 수 없다 |

비교 모델은 `kr-finbert-sc`(문장만 입력)와 `majority`(학습 데이터의 최다 클래스). KR-FinBert-SC는 이 데이터의
라벨 기준으로 학습한 모델이 아니므로, 차이를 모델 구조의 우열로 해석하지 않는다.

## 뉴스 판정

- 021~030과 같은 전처리·매칭(`v2`). 입력 문장은 `제목. 본문 앞 200자`, 대상은 **그 달의 종목명**(`company_name`).
  그 달 이름이 비어 있으면 앞뒤 1개월, 그래도 없으면 마지막으로 쓴 이름.
- 매칭은 `기관` 태그로도 이뤄지므로 입력 문장에 회사명이 없을 수 있다.
- 한 기사가 여러 회사에 연결되면 회사마다 따로 판정한다.

## CV (026과 같은 설계)

baseline 31개, 타깃(다음 거래일 수익률), 뉴스 시점(당일 기사는 쓰지 않음), 최근 5거래일 기사 단위 평균,
뉴스 feature 4개(`news_p_neg`, `news_p_neu`, `news_p_pos`, `news_cnt`), XGBoost 설정, walk-forward CV 2009~2021,
placebo 20개. 정의는 023·026 README 참고.

## 이벤트 스터디 (028과 같은 정의)

day0, 초과수익률, 감성 그룹(평균 점수 ±0.5), 표본 6개, 창 13개. 028 README 참고. `results/event_compare.csv`에
028(KR-FinBert-SC)과 나란히 정리한다. 모델에 따라 그룹에 들어가는 이벤트가 달라지므로, 차이의 크기 비교는
이벤트 수와 함께 본다. 두 모델의 차이는 따로 검정하지 않는다.

## 판정 기준 (031 결과를 보기 전에 정함)

| 질문 | 기준 |
|---|---|
| 뉴스의 증분 효과 | 026과 동일: 월평균 ΔIC의 paired t ≥ 2.0 **이고** placebo 20개 전부보다 큼 |
| 감성과 수익률의 관련 | 028과 동일: `all`과 `holiday_no_price`의 d0, d+1에서 긍정 > 부정이고 \|t\| ≥ 2 |
| 라벨 정확도 | 합격선을 두지 않고 모든 부분집합을 보고한다 |

정확도가 높아져도 증분 효과가 생긴다는 뜻은 아니다. 라벨 정확도, CV, 이벤트 스터디를 모두 보고한다.

## 해석의 한계

- **영역 차이:** KorFin-ASC는 데이터 설명상 뉴스 제목 분류 데이터(KLUE-TC)와 증권사 보고서에서 만든 짧은
  문장이다. 우리 입력은 BigKinds의 `제목 + 본문 앞 200자`다. **우리 뉴스에서의 정확도는 측정하지 않는다.**
- 라벨 데이터의 `NEUTRAL`에는 "판단할 정보가 부족함"이 포함된다. 회사와 무관한 기사가 중립으로 분류된다는
  보장은 없다.
- 데이터 문장에는 평가 기간(2009~2021) 안이나 그 뒤의 자료가 포함될 수 있고, 라벨은 사람이 나중에 붙였다.
  KF-DeBERTa 사전학습 데이터의 기간도 공개되지 않았다.
- 문장 단위로 나눠도 같은 보고서의 비슷한 문장이 학습과 평가에 나뉘어 들어갈 수 있다.
- 2009~2021은 020~030에서도 사용한 CV 구간이다. 통과해도 확정으로 보지 않는다. 023·028 README의 한계도
  적용된다.

## 단계와 출력

| 단계 | 내용 | 출력 |
|---|---|---|
| `train` | 파인튜닝과 라벨 평가 | `features/model/`, `results/asc_metrics.csv`, `asc_test_pred.csv` |
| `panel` | 일별 baseline 패널 | `features/panel.npz` |
| `links` | 기사 ↔ 종목 연결 | `features/links.csv.gz`, `news_days.csv` |
| `check` | (지정할 때만) 20일치 판정, 전체 시간 추정, 예시 10건 | 화면 출력 |
| `score` | (기사, 회사) 쌍 전체 판정. 날짜 단위로 이어서 실행 | `features/sent_asc/` |
| `news` | 종목×거래일 5거래일 평균 | `features/news_5d.csv.gz`, `news_5d_totals.csv` |
| `cv` | XGBoost 286회. 이어서 실행 | `results/folds/`, `results/cv_daily.csv` |
| `report` | CV 요약·플롯 | `results/summary.csv`, `yearly.csv`, `cv_monthly.csv`, `images/cv_monthly.png` |
| `event` | 이벤트 스터디와 028 비교 | `results/event_ar.csv`, `event_counts.csv`, `event_compare.csv` |

파인튜닝 설정을 바꾸면 `features/model/`, `features/sent_asc/`, `features/news_5d*`, `results/`를 지우고 다시
실행해야 한다.

## 실행법

처음 실행할 때 Hugging Face에서 모델과 데이터를 내려받는다. 먼저 `check`까지 실행해 평가 수치, 예시 판정,
예상 시간을 확인한다.

```bash
tmux new -s exp031
mkdir -p members/wooooooooook/031_news_korfinasc_sentiment/logs
uv run python members/wooooooooook/031_news_korfinasc_sentiment/news_korfinasc_sentiment.py train panel links check 2>&1 | tee members/wooooooooook/031_news_korfinasc_sentiment/logs/check.log
uv run python members/wooooooooook/031_news_korfinasc_sentiment/news_korfinasc_sentiment.py 2>&1 | tee members/wooooooooook/031_news_korfinasc_sentiment/logs/run.log
```

분리: `Ctrl+b d` / 재접속: `tmux attach -t exp031`

## 결과

아직 실행 안 함.
