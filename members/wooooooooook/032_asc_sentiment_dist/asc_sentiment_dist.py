"""
asc_sentiment_dist.py: 032 실험 — 031의 회사별 감성 모델이 매칭된 (기사, 회사) 쌍 전체에서 낸 확률의 분포를 보고,
같은 쌍에 대한 KR-FinBert-SC(021)의 결과와 비교한다. 수익률은 쓰지 않는다.

저장된 판정 결과를 읽기만 하므로 모델 추론과 GPU가 필요 없다.
  - 031_news_korfinasc_sentiment/features/sent_asc/ (score 단계 완료 필요), links.csv.gz, news_days.csv
  - 021_news_sentiment_dist/features/sent/

사용법 (프로젝트 루트에서):
    uv run python members/wooooooooook/032_asc_sentiment_dist/asc_sentiment_dist.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[2]
RAW = PROJECT_ROOT / "raw"
NEWS_DIR = RAW / "news"
ASC_DIR = BASE_DIR.parent / "031_news_korfinasc_sentiment" / "features"
KR_DIR = BASE_DIR.parent / "021_news_sentiment_dist" / "features" / "sent"
RESULTS_DIR = BASE_DIR / "results"
IMAGES_DIR = BASE_DIR / "images"

DATA_START, DATA_END = "2001-01-01", "2021-12-31"
BODY_CHARS = 200
SEED = 42
N_SAMPLES = 40                       # 표본 그룹마다
CLASSES = ["부정", "중립", "긍정"]     # 확률 열 순서
MODELS = {"asc": ("회사별 감성 (031)", "#2a78d6"), "kr": ("KR-FinBert-SC (021)", "#d6542a")}
HIST_EDGES = np.linspace(-1, 1, 101)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e3e2de"
CLASS_COLORS = ["#d6542a", "#8a8985", "#2a78d6"]


def header(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


# ===========================================================================
# 판정 결과 모으기
# ===========================================================================

def collect() -> tuple:
    """(쌍 정보, {"asc": (N,3), "kr": (N,3)}). 두 모델의 확률은 같은 (날짜, 기사 행, 회사)에 대응한다."""
    links_path = ASC_DIR / "links.csv.gz"
    if not links_path.exists():
        raise SystemExit(f"031의 연결표가 없음 -> {links_path}")
    links = pd.read_csv(links_path, usecols=["date"], dtype={"date": str})
    days = sorted(links["date"].unique())
    missing = [d for d in days if not (ASC_DIR / "sent_asc" / f"{d}.npz").exists()]
    if missing:
        raise SystemExit(f"031의 판정 결과가 {len(missing)}일 부족함(첫 {missing[0]}) -> 031 score 단계를 먼저 끝내세요.")
    n_articles = pd.read_csv(ASC_DIR / "news_days.csv", dtype={"date": str}).set_index("date")["n_articles"]

    parts, asc, kr = [], [], []
    for date in tqdm(days, desc="days"):
        with np.load(ASC_DIR / "sent_asc" / f"{date}.npz") as z:
            rows, codes, price, probs = z["rows"], z["codes"], z["price"], z["probs"]
        with np.load(KR_DIR / f"{date}.npz") as z:
            old = z["probs"]
        # 행 번호는 "필터링 후 기사 순서"라 두 실험의 기사 수가 같아야 대응이 성립한다
        if len(old) != n_articles[date]:
            raise ValueError(f"{date}: 021 기사 수 {len(old)} != 031 기사 수 {n_articles[date]}")
        parts.append(pd.DataFrame({"date": date, "row": rows, "code": codes.astype(str), "price": price}))
        asc.append(probs.astype(np.float32))
        kr.append(old[rows].astype(np.float32))

    pairs = pd.concat(parts, ignore_index=True)
    if len(pairs) != len(links):
        raise ValueError(f"판정 {len(pairs):,}쌍 != 연결표 {len(links):,}쌍")
    return pairs, {"asc": np.concatenate(asc), "kr": np.concatenate(kr)}


# ===========================================================================
# 요약표
# ===========================================================================

def summarize(probs: np.ndarray) -> dict:
    score = probs[:, 2].astype(float) - probs[:, 0].astype(float)
    pred = probs.argmax(1)
    out = {"n_pairs": len(probs)}
    out.update({f"ratio_{name}": (pred == i).mean() for i, name in enumerate(CLASSES)})
    out.update({f"mean_prob_{name}": probs[:, i].mean() for i, name in enumerate(CLASSES)})
    out.update({"score_mean": score.mean(), "score_std": score.std()})
    for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99):
        out[f"score_q{int(q * 100):02d}"] = np.quantile(score, q)
    out.update({"max_prob_ge_0.9": (probs.max(1) >= 0.9).mean(), "abs_score_lt_0.1": (np.abs(score) < 0.1).mean(),
                "score_ge_0.5": (score >= 0.5).mean(), "score_le_-0.5": (score <= -0.5).mean()})
    return out


def ratios_by(pairs: pd.DataFrame, probs: dict, key: str) -> pd.DataFrame:
    frames = []
    for model, p in probs.items():
        pred = p.argmax(1)
        d = pd.DataFrame({key: pairs[key].to_numpy(), "score": p[:, 2] - p[:, 0]})
        for i, name in enumerate(CLASSES):
            d[name] = pred == i
        g = d.groupby(key)
        t = g[[*CLASSES, "score"]].mean().rename(columns={"score": "score_mean"})
        t.insert(0, "n_pairs", g.size())
        frames.append(t.reset_index().assign(model=model))
    return pd.concat(frames, ignore_index=True)[["model", key, "n_pairs", *CLASSES, "score_mean"]]


# ===========================================================================
# 표본
# ===========================================================================

def load_company_names() -> dict:
    """{(월, 종목코드): 회사명}. 031이 모델에 입력한 이름과 같은 규칙."""
    names = pd.read_csv(RAW / "returns" / "train_2001_2021__company_name.csv", dtype=str, keep_default_na=False)
    names = names.set_index("month").replace("", np.nan)
    names = names[(names.index >= DATA_START[:7]) & (names.index <= DATA_END[:7])]
    names = names.fillna(names.ffill(limit=1)).fillna(names.bfill(limit=1))
    last = names.ffill().iloc[-1]
    names = names.fillna(last.dropna().to_dict())
    return {(m, c): v.strip() for c in names.columns for m, v in names[c].dropna().items()}


def filtered_day(path: Path) -> pd.DataFrame:
    """PREPROCESSING.md 1~4·6번 필터(021·031과 같음 -> 행 번호 일치)."""
    d = pd.read_csv(path, usecols=["제목", "본문", "기관", "분석제외 여부"], dtype=str,
                    keep_default_na=False, encoding="utf-8-sig")
    d = d[(d["제목"].str.strip() != "") & (d["본문"].str.strip() != "")]
    d = d[d["분석제외 여부"].str.strip() == ""]
    d = d.drop_duplicates(["제목", "본문"])
    vc = d["제목"].value_counts()
    return d[~d["제목"].isin(vc[(vc >= 10) & (vc >= 0.01 * len(d))].index)]


def make_samples(pairs: pd.DataFrame, probs: dict) -> pd.DataFrame:
    asc, kr = probs["asc"], probs["kr"]
    a, k = asc.argmax(1), kr.argmax(1)
    groups = {
        "random": np.ones(len(pairs), bool),                       # 정확도를 볼 때는 이 그룹만 사용
        "asc_strong_positive": asc[:, 2] >= 0.9,
        "asc_strong_negative": asc[:, 0] >= 0.9,
        "asc_ambiguous": asc.max(1) < 0.5,
        "asc_pos_kr_neg": (a == 2) & (k == 0),
        "asc_neg_kr_pos": (a == 0) & (k == 2),
        "asc_neutral_kr_strong": (a == 1) & (k != 1) & (kr.max(1) >= 0.9),
        "asc_nonneutral_kr_neutral": (a != 1) & (k == 1),
    }
    rng = np.random.default_rng(SEED)
    picked = []
    for name, mask in groups.items():
        pool = np.flatnonzero(mask)
        for i in rng.choice(pool, size=min(N_SAMPLES, len(pool)), replace=False):
            picked.append((name, int(i)))

    names = load_company_names()
    cache: dict = {}
    rows = []
    for group, i in tqdm(picked, desc="samples"):
        date, row, code = pairs.at[i, "date"], int(pairs.at[i, "row"]), pairs.at[i, "code"]
        if date not in cache:
            cache[date] = filtered_day(NEWS_DIR / f"bigkinds_{date}.csv.gz")
        article = cache[date].iloc[row]
        body = " ".join(article["본문"][:BODY_CHARS].split())
        rows.append({
            "group": group, "date": date, "company": names[(date[:7], code)], "code": code,
            "text": f"{article['제목'].strip()}. {body}",
            **{f"{m}_p_{c}": round(float(probs[m][i, j]), 3)
               for m in MODELS for j, c in enumerate(("neg", "neu", "pos"))},
            "asc_pred": CLASSES[a[i]], "kr_pred": CLASSES[k[i]], "human": "",
        })
    return pd.DataFrame(rows)


# ===========================================================================
# 플롯
# ===========================================================================

def _setup_font() -> None:
    for path in font_manager.findSystemFonts():
        if any(k in path.lower() for k in ("nanum", "cjk", "malgun")):
            font_manager.fontManager.addfont(path)
    installed = {f.name for f in font_manager.fontManager.ttflist}
    name = next((c for c in ("NanumGothic", "Noto Sans CJK KR", "Malgun Gothic", "AppleGothic") if c in installed), None)
    if name:
        plt.rcParams["font.family"] = name
    plt.rcParams["axes.unicode_minus"] = False


def _style(ax) -> None:
    ax.set_facecolor("white")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2)


def _save(fig, name: str) -> None:
    fig.patch.set_facecolor("white")
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / name, dpi=180)
    plt.close(fig)


def plot(probs: dict, hist: pd.DataFrame, by_year: pd.DataFrame) -> None:
    _setup_font()
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    centers = (HIST_EDGES[:-1] + HIST_EDGES[1:]) / 2

    # 1) 감성 점수 분포 (일반·로그 눈금), 세로축은 모델별 전체 대비 비율
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True)
    for ax, log in zip(axes, (False, True)):
        for model, (label, color) in MODELS.items():
            ax.step(centers, hist[model] / hist[model].sum() * 100, where="mid", color=color, lw=1.8, label=label)
        if log:
            ax.set_yscale("log")
        ax.set_ylabel("비율 (%)" + (", 로그 눈금" if log else ""), color=INK2)
        ax.legend(frameon=False)
        _style(ax)
    axes[0].set_title("감성 점수 P(긍정) - P(부정)의 분포 (매칭된 기사-회사 쌍)", loc="left", fontsize=13, color=INK)
    axes[1].set_xlabel("감성 점수", color=INK2)
    _save(fig, "score_hist.png")

    # 2) 클래스별 확률 분포
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    edges = np.linspace(0, 1, 51)
    for j, ax in enumerate(axes):
        for model, (label, color) in MODELS.items():
            counts = np.histogram(probs[model][:, j], bins=edges)[0]
            ax.step((edges[:-1] + edges[1:]) / 2, counts / counts.sum() * 100, where="mid", color=color,
                    lw=1.8, label=label)
        ax.set_yscale("log")
        ax.set_title(f"P({CLASSES[j]})", loc="left", color=INK)
        ax.set_xlabel("확률", color=INK2)
        _style(ax)
    axes[0].set_ylabel("비율 (%), 로그 눈금", color=INK2)
    axes[0].legend(frameon=False, fontsize=9)
    _save(fig, "class_prob_hist.png")

    # 3) 연도별 분류 비율과 평균 점수
    fig, axes = plt.subplots(3, 1, figsize=(11, 9.5), sharex=True)
    for ax, (model, (label, _)) in zip(axes, MODELS.items()):
        t = by_year[by_year["model"] == model]
        years = t["year"].astype(int).to_numpy()
        bottom = np.zeros(len(t))
        for name, color in zip(CLASSES, CLASS_COLORS):
            ax.bar(years, t[name] * 100, bottom=bottom, color=color, label=name, width=0.75)
            bottom += t[name].to_numpy() * 100
        ax.set_title(f"{label}: 연도별 분류 비율", loc="left", fontsize=12, color=INK)
        ax.set_ylabel("%", color=INK2)
        ax.legend(frameon=False, ncol=3, fontsize=9, loc="upper right")
        _style(ax)
    for model, (label, color) in MODELS.items():
        t = by_year[by_year["model"] == model]
        axes[2].plot(t["year"].astype(int), t["score_mean"], color=color, lw=2, marker="o", ms=4, label=label)
    axes[2].axhline(0, color=INK2, lw=1)
    axes[2].set_title("연도별 평균 감성 점수", loc="left", fontsize=12, color=INK)
    axes[2].set_xticks(years)
    axes[2].tick_params(axis="x", rotation=45)
    axes[2].legend(frameon=False, fontsize=9)
    _style(axes[2])
    _save(fig, "by_year.png")


# ===========================================================================
# main
# ===========================================================================

def main() -> None:
    header("[collect] 031·021의 판정 결과 모으기")
    pairs, probs = collect()
    print(f"기사-회사 쌍 {len(pairs):,} / 고유 기사 {len(pairs.drop_duplicates(['date', 'row'])):,} / "
          f"종목 {pairs['code'].nunique():,} / {pairs['date'].min()} ~ {pairs['date'].max()}")
    pairs["year"] = pairs["date"].str[:4]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    summary = pd.DataFrame({m: summarize(p) for m, p in probs.items()}).rename_axis("metric")
    summary.to_csv(RESULTS_DIR / "summary.csv")
    header("요약")
    print(summary.to_string(float_format=lambda v: f"{v:,.4f}"))

    a, k = probs["asc"].argmax(1), probs["kr"].argmax(1)
    cross = pd.DataFrame(np.bincount(a * 3 + k, minlength=9).reshape(3, 3),
                         index=pd.Index(CLASSES, name="asc"), columns=pd.Index(CLASSES, name="kr"))
    cross.to_csv(RESULTS_DIR / "agreement.csv")
    header(f"두 모델의 분류 교차표 (행: 회사별 모델, 열: KR-FinBert-SC) — 일치율 {(a == k).mean():.1%}")
    print(cross.to_string())

    by_year = ratios_by(pairs, probs, "year")
    by_year.to_csv(RESULTS_DIR / "by_year.csv", index=False)
    by_price = ratios_by(pairs, probs, "price")
    by_price.to_csv(RESULTS_DIR / "by_price.csv", index=False)
    header("주가 언급 여부별 (price=1: 주가 움직임을 언급한 기사, 028의 단어 규칙)")
    print(by_price.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    hist = pd.DataFrame({"bin_left": HIST_EDGES[:-1]})
    for model, p in probs.items():
        hist[model] = np.histogram(np.clip(p[:, 2] - p[:, 0], -1, 1), bins=HIST_EDGES)[0]
    hist.to_csv(RESULTS_DIR / "score_hist.csv", index=False)

    make_samples(pairs, probs).to_csv(RESULTS_DIR / "samples.csv", index=False, encoding="utf-8-sig")
    plot(probs, hist, by_year)
    print(f"\n저장 완료 -> {RESULTS_DIR}/, {IMAGES_DIR}/")


if __name__ == "__main__":
    main()
