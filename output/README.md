# 실행 방법

`final-test.py` -> 2022~2025 자체 테스트
`forward-2026.py` -> 2022.01 ~ 2026.06 예측
random_seed = 42 로 고정

## 1. 준비물

- [uv](https://docs.astral.sh/uv/)
- (macOS) `import xgboost` 과정에서 `libomp` 오류 발생 시 아래 명령어 실행
```bash
brew install libomp
``` 
- 아래 모든 명령은 이 `README.md`가 있는 폴더(`output/`)기준으로 실행

## 2. 가상환경 생성 및 패키지 설치

```bash
uv python install 3.12
uv venv --python 3.12
uv pip install -r requirements.txt
```

## 3. 실행

```bash
uv run python final-test.py | tee run_final_test.log
uv run python forward-2026.py | tee run_forward_2026.log
```
