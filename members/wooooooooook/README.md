# 실행 방법

- `053_final_test` -> 2022~2025 자체 테스트
- `054_forward_2026` -> 2022.01 ~ 2026.06 예측
- `041` ~ `052`, `056` -> 모델 선택·분석 실험 (설명과 결과는 각 폴더의 `README.md`)
- random_seed 고정

## 1. 준비물

- [uv](https://docs.astral.sh/uv/)
- (macOS) `import xgboost` 과정에서 `libomp` 오류 발생 시 아래 명령어 실행
```bash
brew install libomp
```
- 데이터 폴더 `raw/`는 `members/`와 같은 위치에 둔다 (이 폴더에서 `../../raw/`)
- 아래 모든 명령은 이 `README.md`가 있는 폴더(`wooooooooook/`) 기준으로 실행

## 2. 가상환경 생성 및 패키지 설치

```bash
uv python install 3.12
uv venv --python 3.12
uv pip install -r requirements.txt
```

## 3. 실행

최종 모델

**053_final_test** — 2022~2025 자체 테스트

```bash
uv run python 053_final_test/final-test.py | tee 053_final_test/run.log
```

**054_forward_2026** — 2022.01 ~ 2026.06 예측

```bash
uv run python 054_forward_2026/forward-2026.py | tee 054_forward_2026/run.log
```

그 외 실험 (각각 독립 실행)

**041_monthly_ridge_xgb** — Ridge·XGBoost·앙상블 비교

```bash
uv run python 041_monthly_ridge_xgb/ridge-xgb.py | tee 041_monthly_ridge_xgb/run.log
```

**042_issuance_and_checks** — 순발행 변수, 결과 점검

```bash
uv run python 042_issuance_and_checks/issuance-checks.py | tee 042_issuance_and_checks/run.log
```

**043_rally_conditioning** — 급등장·1월 대응

```bash
uv run python 043_rally_conditioning/rally-conditioning.py | tee 043_rally_conditioning/run.log
```

**044_long_horizon_flow** — 12개월 순매수

```bash
uv run python 044_long_horizon_flow/long-horizon-flow.py | tee 044_long_horizon_flow/run.log
```

**045_investor_vs_anomaly** — 투자자 유형별 매매 분석

```bash
uv run python 045_investor_vs_anomaly/investor-vs-anomaly.py | tee 045_investor_vs_anomaly/run.log
```

**046_other_corp_signal** — 기타법인 순매수 분석

```bash
uv run python 046_other_corp_signal/other-corp-signal.py | tee 046_other_corp_signal/run.log
```

**047_tax_threshold_january** — 양도세 기준과 1월 효과

```bash
uv run python 047_tax_threshold_january/tax-threshold-january.py | tee 047_tax_threshold_january/run.log
```

**047_train_window** — 학습 창 길이

```bash
uv run python 047_train_window/train-window.py | tee 047_train_window/run.log
```

**048_hparam_search** — 하이퍼파라미터 재선택

```bash
uv run python 048_hparam_search/hparam-search.py | tee 048_hparam_search/run.log
```

**049_flow_acceleration** — 수급 가속 변수

```bash
uv run python 049_flow_acceleration/flow-acceleration.py | tee 049_flow_acceleration/run.log
```

**050_flag_ablation** — 결측 표시 제거

```bash
uv run python 050_flag_ablation/flag-ablation.py | tee 050_flag_ablation/run.log
```

**051_hparam_recheck** — 설정 재확인

```bash
uv run python 051_hparam_recheck/hparam-recheck.py | tee 051_hparam_recheck/run.log
```

**052_debt_feature** — 부채 변수

```bash
uv run python 052_debt_feature/debt-feature.py | tee 052_debt_feature/run.log
```

**056_slide_support** — 발표용 비교

```bash
uv run python 056_slide_support/slide-support.py | tee 056_slide_support/run.log
```

- `052`는 부채 데이터(`raw/debt_raw.csv`, `raw/debt_disclosure/`)가 추가로 필요
- `055_dev_period`는 실행 파일 없이 결과만 보관
