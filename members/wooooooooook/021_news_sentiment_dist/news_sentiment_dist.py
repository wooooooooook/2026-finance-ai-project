"""
news_sentiment_dist.py: 021 실험 — raw/news의 모든 기사(제목 + 본문)를 KR-FinBert-SC 감성 분류 모델에
통과시켜 감성 점수의 분포를 확인한다. 다른 실험의 캐시를 쓰지 않고 원문부터 계산한다.

실행 순서:
  1. score  : 날짜별로 필터링 → 모델 통과 → [부정, 중립, 긍정] 확률 저장 (날짜 단위 캐시, 중단 후 이어서 실행)
  2. report : 분포 요약표·플롯, 눈으로 확인할 기사 표본

사용법 (프로젝트 루트에서):
    uv run python members/wooooooooook/021_news_sentiment_dist/news_sentiment_dist.py                 # score + report
    uv run python members/wooooooooook/021_news_sentiment_dist/news_sentiment_dist.py report          # report만
    옵션: --start 2001-01-01 --end 2025-12-31 --batch 256 --workers 8
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")   # DataLoader 워커(fork)와 토크나이저 스레드 충돌 방지

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib import font_manager
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[2]
NEWS_DIR = PROJECT_ROOT / "raw" / "news"
SCORE_DIR = BASE_DIR / "features" / "sent"
RESULTS_DIR = BASE_DIR / "results"
IMAGES_DIR = BASE_DIR / "images"

MODEL_NAME = "snunlp/KR-FinBert-SC"
MAX_LEN = 256
BODY_CHARS = 200
EXPECTED_TOTAL = 29_356_582   # 전 기간(2001~2025)에 같은 전처리를 적용한 기사 수(대조용)
SEED = 42
SAMPLES_PER_GROUP = 40
NAMES = ["negative", "neutral", "positive"]   # 저장하는 확률 열 순서
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e3e2de"
COLORS = {"negative": "#e34948", "neutral": "#8a8985", "positive": "#2a78d6"}

# 모델이 상식적으로 동작하는지 보는 예문(실행 시작 때 확률을 출력)
PROBE_TEXTS = [
    "삼성전자, 3분기 영업이익 사상 최대치 경신",
    "A사, 대규모 적자 전환에 주가 급락",
    "B사, 회계부정 혐의로 검찰 압수수색",
    "C사, 대형 수주 성공에 상한가",
    "서울 낮 최고기온 25도, 맑은 날씨 이어져",
    "D사, 오는 15일 정기 주주총회 개최",
]


def header(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def day_of(path: Path) -> str:
    return path.name.removesuffix(".csv.gz").replace("bigkinds_", "")


def news_files(start: str, end: str) -> list:
    return sorted(p for p in NEWS_DIR.glob("bigkinds_*.csv.gz") if start <= day_of(p) <= end)


def read_day_texts(path: Path) -> list:
    """PREPROCESSING.md 1~4·6번 필터 후 모델 입력 "제목. 본문 앞 200자" 목록(행 순서 고정)."""
    d = pd.read_csv(path, usecols=["제목", "본문", "분석제외 여부"], dtype=str,
                    keep_default_na=False, encoding="utf-8-sig")
    d = d[(d["제목"].str.strip() != "") & (d["본문"].str.strip() != "")]
    d = d[d["분석제외 여부"].str.strip() == ""]
    d = d.drop_duplicates(["제목", "본문"])
    vc = d["제목"].value_counts()
    d = d[~d["제목"].isin(vc[(vc >= 10) & (vc >= 0.01 * len(d))].index)]
    text = d["제목"].str.strip() + ". " + d["본문"].str.slice(0, BODY_CHARS).str.replace(r"\s+", " ", regex=True)
    return text.tolist()


class DayDataset(Dataset):
    """하루치 기사를 읽어 토큰화(패딩 없이)까지 워커에서 처리한다."""

    def __init__(self, files: list, tokenizer):
        self.files, self.tokenizer = files, tokenizer

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        texts = read_day_texts(self.files[i])
        ids = self.tokenizer(texts, truncation=True, max_length=MAX_LEN)["input_ids"] if texts else []
        return day_of(self.files[i]), ids


def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).eval().to(device)
    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    order = [next(k for k, v in id2label.items() if name[:3] in v) for name in NAMES]
    print(f"device={device}, 모델 라벨={id2label} → 저장 순서 {NAMES}")
    return model, tokenizer, device, order


def predict(model, device, order: list, ids: list, pad_id: int, batch_size: int) -> np.ndarray:
    """ids(토큰 id 리스트들)의 [부정, 중립, 긍정] 확률. 길이순으로 묶어 패딩을 줄이고 원래 순서로 되돌린다."""
    out = np.empty((len(ids), 3), dtype=np.float32)
    by_len = np.argsort([len(x) for x in ids], kind="stable")
    use_amp = device.type == "cuda"
    for s in range(0, len(ids), batch_size):
        idx = by_len[s:s + batch_size]
        width = max(len(ids[i]) for i in idx)
        input_ids = np.full((len(idx), width), pad_id, dtype=np.int64)
        mask = np.zeros((len(idx), width), dtype=np.int64)
        for r, i in enumerate(idx):
            input_ids[r, :len(ids[i])] = ids[i]
            mask[r, :len(ids[i])] = 1
        with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(input_ids=torch.from_numpy(input_ids).to(device),
                           attention_mask=torch.from_numpy(mask).to(device)).logits
        out[idx] = torch.softmax(logits.float(), dim=-1).cpu().numpy()[:, order]
    return out


def stage_score(start: str, end: str, batch_size: int, workers: int) -> None:
    header("[score] 전체 뉴스 감성 점수 계산")
    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    files = news_files(start, end)
    todo = [p for p in files if not (SCORE_DIR / f"{day_of(p)}.npz").exists()]
    print(f"대상 {len(files)}일 ({start} ~ {end}), 계산 필요 {len(todo)}일")

    model, tokenizer, device, order = load_model()
    probe = predict(model, device, order, tokenizer(PROBE_TEXTS, truncation=True, max_length=MAX_LEN)["input_ids"],
                    tokenizer.pad_token_id, batch_size)
    print("\n동작 확인용 예문 [부정 / 중립 / 긍정]:")
    for text, p in zip(PROBE_TEXTS, probe):
        print(f"  {p[0]:.3f} / {p[1]:.3f} / {p[2]:.3f}  {text}")
    if not todo:
        return

    loader = DataLoader(DayDataset(todo, tokenizer), batch_size=None, num_workers=workers,
                        prefetch_factor=2 if workers else None, collate_fn=lambda x: x)
    n_done = 0
    bar = tqdm(loader, total=len(todo), desc="days")
    for date, ids in bar:
        probs = (predict(model, device, order, ids, tokenizer.pad_token_id, batch_size)
                 if ids else np.zeros((0, 3), dtype=np.float32))
        n_tokens = np.asarray([len(x) for x in ids], dtype=np.int16)
        tmp = SCORE_DIR / f"{date}.tmp.npz"       # 임시 파일에 쓴 뒤 이름을 바꿔, 중단돼도 깨진 캐시가 남지 않게 함
        np.savez(tmp, probs=probs, n_tokens=n_tokens)
        tmp.replace(SCORE_DIR / f"{date}.npz")
        n_done += len(ids)
        bar.set_postfix(articles=f"{n_done:,}")
    print(f"저장 완료 -> {SCORE_DIR} (이번 실행 {n_done:,}건)")


# ===========================================================================
# report
# ===========================================================================

def _setup_korean_font() -> str | None:
    for path in font_manager.findSystemFonts():
        if any(k in path.lower() for k in ("nanum", "cjk", "malgun")):
            font_manager.fontManager.addfont(path)
    installed = {f.name for f in font_manager.fontManager.ttflist}
    name = next((c for c in ("NanumGothic", "Noto Sans CJK KR", "Malgun Gothic", "AppleGothic") if c in installed), None)
    if name:
        plt.rcParams["font.family"] = name
        plt.rcParams["axes.unicode_minus"] = False
    return name


def _style(ax) -> None:
    ax.set_facecolor("white")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2)


def stage_report(start: str, end: str) -> None:
    header("[report] 감성 점수 분포")
    files = news_files(start, end)
    done = [p for p in files if (SCORE_DIR / f"{day_of(p)}.npz").exists()]
    if not done:
        print("계산된 점수가 없음 → score 단계 먼저 실행")
        return
    if len(done) < len(files):
        print(f"주의: {len(files)}일 중 {len(done)}일만 계산됨. 아래는 부분 결과")

    probs, n_tokens, lengths = [], [], []
    for p in tqdm(done, desc="load"):
        with np.load(SCORE_DIR / f"{day_of(p)}.npz") as z:
            probs.append(z["probs"])
            n_tokens.append(z["n_tokens"])
        lengths.append(len(probs[-1]))
    P, T = np.concatenate(probs), np.concatenate(n_tokens)
    score = P[:, 2] - P[:, 0]
    pred = P.argmax(axis=1).astype(np.int8)
    year = np.repeat([int(day_of(p)[:4]) for p in done], lengths)
    total = len(score)
    if len(done) == len(files) and start <= "2001-01-01" and end >= "2025-12-31":
        print(f"기사 수 대조: {total:,} / 기대값 {EXPECTED_TOTAL:,} → {'일치' if total == EXPECTED_TOTAL else '불일치(확인 필요)'}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    q = np.quantile(score, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    summary = {"n_articles": total}
    summary.update({f"share_{n}": float((pred == i).mean()) for i, n in enumerate(NAMES)})
    summary.update({"score_mean": float(score.mean()), "score_std": float(score.std())})
    summary.update({f"score_p{int(k * 100):02d}": float(v)
                    for k, v in zip([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99], q)})
    summary["share_maxprob_ge_0.9"] = float((P.max(axis=1) >= 0.9).mean())
    summary["share_abs_score_lt_0.1"] = float((np.abs(score) < 0.1).mean())
    summary["n_tokens_median"] = float(np.median(T))
    summary["share_truncated_256"] = float((T >= MAX_LEN).mean())
    pd.Series(summary, name="value").rename_axis("metric").to_csv(RESULTS_DIR / "summary.csv")
    print(pd.Series(summary).to_string())

    by_year = pd.DataFrame({"year": year, "score": score, **{n: pred == i for i, n in enumerate(NAMES)}})
    by_year = by_year.groupby("year").agg(n_articles=("score", "size"), score_mean=("score", "mean"),
                                          score_std=("score", "std"), negative=("negative", "mean"),
                                          neutral=("neutral", "mean"), positive=("positive", "mean")).reset_index()
    by_year.to_csv(RESULTS_DIR / "by_year.csv", index=False)
    print("\n" + by_year.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    bins = np.linspace(-1, 1, 81)
    counts = np.histogram(score, bins)[0]
    pd.DataFrame({"bin_left": bins[:-1], "bin_right": bins[1:], "n": counts, "share": counts / total}).to_csv(
        RESULTS_DIR / "score_hist.csv", index=False)

    ko = _setup_korean_font()
    print(f"폰트: {ko or '한글 폰트 없음 → 영어 라벨 사용'}")
    label = {"negative": "부정", "neutral": "중립", "positive": "긍정"} if ko else {n: n for n in NAMES}
    span = f"{year.min()}-{year.max()}, n={total:,}"

    # 플롯 1: 감성 점수 분포 (일반 눈금 / 로그 눈금)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    fig.patch.set_facecolor("white")
    for ax, logy in zip(axes, (False, True)):
        ax.bar(bins[:-1], counts / total, width=np.diff(bins), align="edge", color="#2a78d6")
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("감성 점수 = 긍정 확률 − 부정 확률" if ko else "score = P(positive) − P(negative)", color=INK2)
        ax.set_ylabel("기사 비율" if ko else "share of articles", color=INK2)
        _style(ax)
    axes[0].set_title(("전체 뉴스 감성 점수 분포" if ko else "Sentiment score distribution") + f" ({span})",
                      loc="left", fontsize=12, color=INK)
    axes[1].set_title("같은 분포, 로그 눈금" if ko else "Same, log scale", loc="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "score_hist.png", dpi=180)
    plt.close(fig)

    # 플롯 2: 클래스별 확률 분포
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
    fig.patch.set_facecolor("white")
    pbins = np.linspace(0, 1, 51)
    for i, (ax, n) in enumerate(zip(axes, NAMES)):
        ax.bar(pbins[:-1], np.histogram(P[:, i], pbins)[0] / total, width=np.diff(pbins), align="edge",
               color=COLORS[n])
        ax.set_yscale("log")
        ax.set_title((f"{label[n]} 확률 분포" if ko else f"P({n})")
                     + (f" · 최다 분류 비율 {(pred == i).mean():.1%}" if ko else f" · argmax {(pred == i).mean():.1%}"),
                     loc="left", fontsize=11, color=INK)
        ax.set_xlabel("확률" if ko else "probability", color=INK2)
        _style(ax)
    axes[0].set_ylabel("기사 비율 (로그)" if ko else "share of articles (log)", color=INK2)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "class_prob_hist.png", dpi=180)
    plt.close(fig)

    # 플롯 3: 연도별 분류 비율과 평균 점수 (단위가 달라 축을 나눔)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    fig.patch.set_facecolor("white")
    for n in NAMES:
        ax1.plot(by_year["year"], by_year[n], color=COLORS[n], lw=2, marker="o", ms=4, label=label[n])
    ax1.set_ylim(0, 1)
    ax1.set_ylabel("분류 비율" if ko else "class share", color=INK2)
    ax1.set_title("연도별 감성 분류 비율" if ko else "Predicted class share by year", loc="left", fontsize=12, color=INK)
    ax1.legend(frameon=False, fontsize=10, loc="upper right")
    _style(ax1)
    ax2.plot(by_year["year"], by_year["score_mean"], color="#2a78d6", lw=2, marker="o", ms=4)
    ax2.axhline(0, color=INK2, lw=1)
    ax2.set_ylabel("평균 감성 점수" if ko else "mean score", color=INK2)
    ax2.set_xticks(by_year["year"].tolist()[::2])
    _style(ax2)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "by_year.png", dpi=180)
    plt.close(fig)

    save_samples(done, np.cumsum([0] + lengths), P, score, pred, year)
    print(f"\n저장 완료 -> {RESULTS_DIR}/, {IMAGES_DIR}/")


def save_samples(done: list, offsets: np.ndarray, P: np.ndarray, score: np.ndarray, pred: np.ndarray,
                 year: np.ndarray) -> None:
    """눈으로 정확도를 확인할 표본. human 열에 negative/neutral/positive를 직접 적어 model 열과 비교한다."""
    rng = np.random.default_rng(SEED)
    groups = {
        "random": np.arange(len(score)),
        "strong_positive": np.flatnonzero(score >= 0.9),
        "strong_negative": np.flatnonzero(score <= -0.9),
        "ambiguous": np.flatnonzero(P.max(axis=1) < 0.6),
    }
    picked = [(g, int(i)) for g, idx in groups.items() if len(idx)
              for i in rng.choice(idx, size=min(SAMPLES_PER_GROUP, len(idx)), replace=False)]
    day_idx = np.searchsorted(offsets, [i for _, i in picked], side="right") - 1
    cache = {d: read_day_texts(done[d]) for d in tqdm(np.unique(day_idx), desc="sample texts")}
    rows = [{"group": g, "year": int(year[i]), "text": cache[d][i - offsets[d]],
             "p_negative": round(float(P[i, 0]), 3), "p_neutral": round(float(P[i, 1]), 3),
             "p_positive": round(float(P[i, 2]), 3), "model": NAMES[pred[i]], "human": ""}
            for (g, i), d in zip(picked, day_idx)]
    sample = pd.DataFrame(rows)
    sample.to_csv(RESULTS_DIR / "samples.csv", index=False)
    for g in ("strong_positive", "strong_negative", "random"):
        print(f"\n[{g}] 예시")
        for r in sample[sample["group"] == g].head(8).itertuples():
            print(f"  {r.model:8s} {r.p_positive - r.p_negative:+.2f} | {r.text[:90]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stages", nargs="*", choices=["score", "report"], help="생략하면 score와 report 모두")
    ap.add_argument("--start", default="2001-01-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    stages = args.stages or ["score", "report"]
    if "score" in stages:
        stage_score(args.start, args.end, args.batch, args.workers)
    if "report" in stages:
        stage_report(args.start, args.end)


if __name__ == "__main__":
    main()
