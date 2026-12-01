# 032_asc_sentiment_dist

031의 회사별 감성 모델(KorFin-ASC로 파인튜닝한 KF-DeBERTa)이 우리 뉴스에서 어떻게 판정하는지 분포를 보고,
**같은 (기사, 회사) 쌍**에 대한 KR-FinBert-SC(021)의 결과와 비교한다. 수익률은 쓰지 않는다.

## 대상

- 2001~2021년, 매칭(`v2`)된 **(기사, 회사) 쌍 전체**. 회사별 모델은 회사 이름을 함께 입력해야 하므로 회사에
  연결되지 않은 기사는 대상이 아니다. 2022~2025는 포함하지 않는다.
- 021의 분포(2001~2025 전체 기사 29,356,582건)와는 대상이 달라 **수치를 직접 비교하지 않는다.** 이 실험의
  KR-FinBert-SC 수치는 같은 쌍으로 다시 계산한 것이다.
- 한 기사가 여러 회사에 연결되면 쌍마다 센다. KR-FinBert-SC는 회사를 입력받지 않아 같은 기사의 쌍에는 같은
  값이 들어간다.
- 저장된 확률(`031/features/sent_asc/`, `021/features/sent/`)을 읽기만 한다. 추론과 GPU는 필요 없다.

## 출력

| 파일 | 내용 |
|---|---|
| `results/summary.csv` | 모델별 분류 비율, 평균 확률, 점수 `P(긍정) − P(부정)`의 평균·표준편차·분위수, 확률 0.9 이상 비율, \|점수\| < 0.1 비율, 점수 ±0.5 이상 비율 |
| `results/agreement.csv` | 두 모델의 분류 교차표 |
| `results/by_year.csv`, `by_price.csv` | 연도별, 주가 언급 여부별 분류 비율과 평균 점수 |
| `results/score_hist.csv` | 점수 히스토그램 값 |
| `results/samples.csv` | 그룹별 40건: 무작위, 강한 긍정·부정, 애매함, 두 모델의 판정이 반대·한쪽만 중립 |
| `images/score_hist.png`, `class_prob_hist.png`, `by_year.png` | 점수 분포, 클래스별 확률 분포, 연도별 비율 |

## 해석할 때 주의

- 분포와 두 모델의 일치율은 **정확도가 아니다.** 우리 뉴스에는 정답 라벨이 없다. 031의 KorFin-ASC 정확도는
  다른 영역의 문장에서 잰 값이다.
- `samples.csv`에서 `random` 외의 그룹은 조건을 걸어 뽑았으므로 오류율로 환산하지 않는다. 정확도를 대략
  보려면 `random` 40건의 `human` 열을 채운다.
- 높은 확률이 높은 정확도를 뜻하지 않는다.
- 분포를 본 뒤 031의 파인튜닝 설정이나 판정 기준을 바꾸지 않는다.

## 실행법

031의 `score` 단계가 끝난 뒤 실행한다. 021의 감성 확률도 필요하다.

```bash
tmux new -s exp032
mkdir -p members/wooooooooook/032_asc_sentiment_dist/logs
uv run python members/wooooooooook/032_asc_sentiment_dist/asc_sentiment_dist.py 2>&1 | tee members/wooooooooook/032_asc_sentiment_dist/logs/run.log
```

분리: `Ctrl+b d` / 재접속: `tmux attach -t exp032`

## 결과

아직 실행 안 함.
