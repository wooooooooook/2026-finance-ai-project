"""
news_event_study.py: 028 실험 — 뉴스 감성별 이벤트 스터디. 예측 모델 없이, 긍정 뉴스가 연결된 종목과 부정 뉴스가
연결된 종목의 초과수익률이 기사 날짜 전후(−5 ~ +5거래일)에 어떻게 다른지 비교한다.

실행 순서:
  links : 기사 ↔ 종목 연결(v2) + 021 감성 점수를 (day0, 종목, 휴장일 여부, 주가 언급 여부)로 합산 (캐시)
  study : 초과수익률 계산, 감성 그룹별 비교, 표·플롯

2001-01 ~ 2021-12만 사용한다. GPU는 필요 없다.

사용법 (프로젝트 루트에서):
    uv run python members/wooooooooook/028_news_event_study/news_event_study.py
    uv run python members/wooooooooook/028_news_event_study/news_event_study.py study
"""

import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from tqdm import tqdm

# ===========================================================================
# 설정
# ===========================================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[2]
RAW = PROJECT_ROOT / "raw"
NEWS_DIR = RAW / "news"
SENT_DIR = BASE_DIR.parent / "021_news_sentiment_dist" / "features" / "sent"   # 날짜별 [부정, 중립, 긍정] 확률

FEATURES_DIR = BASE_DIR / "features"
RESULTS_DIR = BASE_DIR / "results"
IMAGES_DIR = BASE_DIR / "images"
LINKS_PATH = FEATURES_DIR / "events.csv.gz"

DATA_START, DATA_END = "2001-01-01", "2021-12-31"
EXCLUDED_CODES = {"004730", "217590"}
N_CORES = os.cpu_count() or 1
N_WORKERS = min(N_CORES, 32)

# --- 매칭 규칙 v2 (019·020·022·023과 동일) ---
MONTH_TOLERANCE = 1
MIN_NAME_LEN = 3
ALLOW_SHORT_NAMES = {"kt"}
MAX_CODES_PER_ARTICLE = 4
MARKET_REPORT_KEYWORDS = ("시황", "매매동향", "동시호가", "거래소공시", "시세표")
PARTICLES = ("에서", "에게", "으로", "까지", "부터", "보다", "처럼", "은", "는", "이", "가", "을", "를",
             "의", "에", "도", "와", "과", "로", "만", "께", "측", "발")
BROKERS = ["신한", "메리츠", "하나", "대신", "삼성", "한화", "현대", "교보", "동양", "대우", "lg", "sk", "굿모닝",
           "동부", "우리", "nh", "kb", "유진", "이트레이드", "키움", "한투", "미래에셋", "ibk", "하이", "부국",
           "신영", "cj", "한양", "동원", "서울", "bnk", "dgb", "푸르덴셜", "리딩", "유화", "한국"]
BROKER_TAIL = re.compile(
    r"\s*[-–—]\s*(?:" + "|".join(map(re.escape, BROKERS)) + r")(?:증권|투자증권|투자|금융투자|종금|리서치)?\s*$")
ASCII_CONT = re.compile(r"\s[a-z0-9]")

# --- 이벤트 스터디 (결과를 보기 전에 정함) ---
# 주가 움직임을 언급한 기사: 이미 일어난 가격 변화를 보도했을 수 있어 따로 본다 (제목 + 본문 앞 200자)
PRICE_WORDS = re.compile(
    r"주가|상한가|하한가|급등|급락|폭등|폭락|강세|약세|신고가|신저가|상승\s?마감|하락\s?마감|오름세|내림세|"
    r"거래를\s?마|장중|장\s?마감|종가")
SCORE_CUT = 0.5                  # 종목×day0 평균 점수 ≥ +0.5 긍정, ≤ −0.5 부정, 그 사이는 중립·혼합
GROUPS = ["pos", "mid", "neg"]
OFFSETS = list(range(-5, 6))
CAR_WINDOWS = {"car[-5,-1]": (-5, -1), "car[+1,+5]": (1, 5)}
WINDOWS = [f"d{k:+d}" if k else "d0" for k in OFFSETS] + list(CAR_WINDOWS)
SAMPLES = {                      # 이름 -> (휴장일 여부 필터, 주가 언급 필터). None은 전체
    "all": (None, None),
    "no_price": (None, 0),
    "price": (None, 1),
    "trading_day": (0, None),
    "holiday": (1, None),
    "holiday_no_price": (1, 0),
}

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e3e2de"
GROUP_STYLE = {"pos": ("#2a78d6", "긍정"), "mid": ("#8a8985", "중립·혼합"), "neg": ("#d6542a", "부정")}
SAMPLE_STYLE = {"all": ("#0b0b0b", "전체 기사"), "no_price": ("#2a78d6", "주가 언급 없는 기사"),
                "holiday_no_price": ("#d6542a", "휴장일 + 주가 언급 없음")}


def header(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def norm_text(s: str) -> str:
    return s.replace("&", "").replace("㈜", "").replace("(주)", "").lower()


# ===========================================================================
# 가격
# ===========================================================================

def _load_tickers() -> list:
    cols = pd.read_csv(RAW / "returns" / "train_2001_2021__adjusted_monthly_return.csv", nrows=0).columns
    return sorted(str(c) for c in cols if c != "month" and str(c) not in EXCLUDED_CODES)


def _load_ticker_wide(folder: str, cols: list, tickers: list) -> dict:
    """raw/{folder}/{종목코드}.csv들을 {col: 날짜×종목}으로 읽는다. DATA_END 이후 행은 읽은 즉시 버린다."""
    def read(t: str):
        path = RAW / folder / f"{t}.csv"
        if not path.exists():
            return t, None
        d = pd.read_csv(path, usecols=["날짜", *cols], dtype={"날짜": str})
        d = d[d["날짜"] <= DATA_END].drop_duplicates("날짜").set_index("날짜")
        return t, d[cols].apply(pd.to_numeric, errors="coerce")

    with ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
        loaded = dict(tqdm(pool.map(read, tickers), total=len(tickers), desc=f"load {folder}"))
    loaded = {t: d for t, d in loaded.items() if d is not None and len(d)}
    dates = sorted(set().union(*(d.index for d in loaded.values())))
    return {c: pd.DataFrame({t: d[c] for t, d in loaded.items()}).reindex(index=dates, columns=tickers)
            for c in cols}


def load_abnormal_returns() -> pd.DataFrame:
    """초과수익률 = 종목 일간 수익률 − 같은 날 같은 시총 3분위(전 거래일 시총 기준) 종목의 동일가중 평균."""
    tickers = _load_tickers()
    price = _load_ticker_wide("daily_price_adjusted", ["수정종가", "거래량"], tickers)
    adj_close, volume = price["수정종가"], price["거래량"]
    mcap = _load_ticker_wide("daily_marketcap", ["시가총액"], tickers)["시가총액"]
    mcap = mcap.reindex(index=adj_close.index, columns=tickers)

    # PREPROCESSING.md 9번: 거래정지 전후와 가격제한폭(±30%) 초과 수익률은 결측
    ret = adj_close.pct_change(fill_method=None)
    halted = (volume == 0) | (volume.shift(1) == 0)
    ret = ret.where(~halted & (ret.abs() <= 0.30))

    size_pct = mcap.where(mcap > 0).shift(1).rank(axis=1, pct=True)
    tercile = np.ceil(size_pct * 3)
    abnormal = pd.DataFrame(np.nan, index=ret.index, columns=ret.columns)
    for k in (1, 2, 3):
        part = ret.where(tercile == k)
        abnormal = abnormal.fillna(part.sub(part.mean(axis=1), axis=0))
    return abnormal


def load_calendar() -> np.ndarray:
    tickers = _load_tickers()
    close = _load_ticker_wide("daily_price_adjusted", ["수정종가"], tickers)["수정종가"]
    return np.asarray(close.index, dtype=str)


# ===========================================================================
# 단계 1: 기사 ↔ 종목 연결
# ===========================================================================

def build_alias() -> dict:
    """alias[정규화된 종목명][월] = 종목코드 (그 달 그 이름을 쓴 종목이 하나일 때만)."""
    names = pd.read_csv(RAW / "returns" / "train_2001_2021__company_name.csv", dtype=str, keep_default_na=False)
    names = names.set_index("month")
    names = names[(names.index >= DATA_START[:7]) & (names.index <= DATA_END[:7])]
    months = list(names.index)
    by_name: dict = defaultdict(lambda: defaultdict(set))
    for code in names.columns:
        if code in EXCLUDED_CODES:
            continue
        for i, nm in enumerate(names[code].tolist()):
            n = norm_text(nm.strip())
            if len(n) < MIN_NAME_LEN and n not in ALLOW_SHORT_NAMES:
                continue
            for j in range(i - MONTH_TOLERANCE, i + MONTH_TOLERANCE + 1):
                if 0 <= j < len(months):
                    by_name[n][months[j]].add(code)
    return {n: {m: next(iter(cs)) for m, cs in bm.items() if len(cs) == 1} for n, bm in by_name.items()}


def _trie_regex(node: dict) -> str:
    branches = [re.escape(ch) + _trie_regex(node[ch]) for ch in sorted(k for k in node if k != "")]
    if not branches:
        return ""
    body = branches[0] if len(branches) == 1 else "(?:" + "|".join(branches) + ")"
    return f"(?:{body})?" if "" in node else body


def build_pattern(names) -> str:
    trie: dict = {}
    for name in names:
        node = trie
        for ch in name:
            node = node.setdefault(ch, {})
        node[""] = {}
    suffix = r"(?=(?:" + "|".join(PARTICLES) + r")?(?![0-9A-Za-z가-힣]))"
    return r"(?<![0-9A-Za-z가-힣])" + _trie_regex(trie) + suffix


_PATTERN = None
_ALIAS: dict = {}


def _init_worker(pattern: str, alias: dict) -> None:
    global _PATTERN, _ALIAS
    _PATTERN = re.compile(pattern)
    _ALIAS = alias


def _find_names(text: str, month_alias: dict) -> set:
    found = set()
    for m in _PATTERN.finditer(text):
        name = m.group(0)
        if name not in month_alias:
            continue
        if name[-1].isascii() and ASCII_CONT.match(text, m.end()):
            continue
        found.add(name)
    return found


def day_of(path: Path) -> str:
    return path.name.removesuffix(".csv.gz").replace("bigkinds_", "")


def process_day(path_str: str):
    """하루치: 021과 같은 필터(→ 감성 확률 행 순서가 일치) → v2 연결 → (종목, 주가 언급)별 [기사 수, 점수 합]."""
    path = Path(path_str)
    date = day_of(path)
    month = date[:7]
    d = pd.read_csv(path, usecols=["제목", "본문", "기관", "분석제외 여부"], dtype=str,
                    keep_default_na=False, encoding="utf-8-sig")
    d = d[(d["제목"].str.strip() != "") & (d["본문"].str.strip() != "")]
    d = d[d["분석제외 여부"].str.strip() == ""]
    d = d.drop_duplicates(["제목", "본문"])
    vc = d["제목"].value_counts()
    d = d[~d["제목"].isin(vc[(vc >= 10) & (vc >= 0.01 * len(d))].index)]
    with np.load(SENT_DIR / f"{date}.npz") as z:
        probs = z["probs"]
    if len(probs) != len(d):
        raise ValueError(f"{date}: 감성 확률 {len(probs)}행 ≠ 필터링 기사 {len(d)}건 (행 순서 대응이 깨짐)")
    score = probs[:, 2].astype(float) - probs[:, 0].astype(float)

    month_alias = {n: bm[month] for n, bm in _ALIAS.items() if month in bm}
    acc: dict = defaultdict(lambda: np.zeros(2))      # (code, 주가 언급) -> [기사 수, 점수 합]
    rows = zip(d["제목"].tolist(), d["본문"].tolist(), d["기관"].tolist())
    for i, (title, body, org) in enumerate(rows):
        tn = norm_text(title)
        if any(k in tn for k in MARKET_REPORT_KEYWORDS):
            continue
        codes = {month_alias[n] for n in _find_names(BROKER_TAIL.sub("", tn), month_alias)}
        codes |= {month_alias[n] for n in (norm_text(t.strip()) for t in org.split(",")) if n in month_alias}
        if not codes or len(codes) >= MAX_CODES_PER_ARTICLE:
            continue
        price = int(bool(PRICE_WORDS.search(f"{title} {body[:200]}")))
        for c in codes:
            row = acc[(c, price)]
            row[0] += 1
            row[1] += score[i]
    return date, dict(acc)


def stage_links() -> None:
    header("[links] 기사 ↔ 종목 연결(v2) + 감성 점수 합산")
    if LINKS_PATH.exists():
        print(f"이미 존재 -> {LINKS_PATH}")
        return
    calendar = load_calendar()
    files = sorted(p for p in NEWS_DIR.glob("bigkinds_*.csv.gz")
                   if DATA_START <= day_of(p) <= DATA_END and day_of(p) <= calendar[-1])
    missing = [day_of(p) for p in files if not (SENT_DIR / f"{day_of(p)}.npz").exists()]
    if missing:
        raise SystemExit(f"021 감성 점수가 {len(missing)}일 부족함(첫 {missing[0]}, 끝 {missing[-1]}).")
    alias = build_alias()
    print(f"기사 파일 {len(files)}개, 종목명 {len(alias)}개")

    # day0 = 기사 날짜가 거래일이면 그날, 휴장일이면 다음 거래일
    acc: dict = defaultdict(lambda: np.zeros(2))      # (day0, code, 휴장일, 주가 언급) -> [기사 수, 점수 합]
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_worker,
                             initargs=(build_pattern(alias), alias)) as pool:
        for news_date, day_acc in tqdm(pool.map(process_day, map(str, files), chunksize=8),
                                       total=len(files), desc="news files"):
            day0 = str(calendar[np.searchsorted(calendar, news_date, side="left")])
            holiday = int(day0 != news_date)
            for (code, price), row in day_acc.items():
                acc[(day0, code, holiday, price)] += row

    out = pd.DataFrame([(*k, int(v[0]), v[1]) for k, v in acc.items()],
                       columns=["day0", "code", "holiday", "price", "n", "score_sum"])
    out = out.sort_values(["day0", "code", "holiday", "price"])
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    tmp = FEATURES_DIR / "events.tmp.csv.gz"
    out.to_csv(tmp, index=False)
    tmp.replace(LINKS_PATH)
    print(f"저장 완료 -> {LINKS_PATH} ({len(out):,}행, 기사-종목 연결 {out['n'].sum():,}건)")


# ===========================================================================
# 단계 2: 이벤트 스터디
# ===========================================================================

def build_events(links: pd.DataFrame, holiday, price) -> pd.DataFrame:
    """표본 조건에 맞는 기사만 모아 (day0, 종목) 이벤트를 만들고 감성 그룹을 붙인다."""
    if holiday is not None:
        links = links[links["holiday"] == holiday]
    if price is not None:
        links = links[links["price"] == price]
    ev = links.groupby(["day0", "code"], as_index=False)[["n", "score_sum"]].sum()
    score = ev["score_sum"] / ev["n"]
    ev["group"] = np.select([score >= SCORE_CUT, score <= -SCORE_CUT], ["pos", "neg"], default="mid")
    return ev


def attach_returns(ev: pd.DataFrame, abnormal: pd.DataFrame) -> pd.DataFrame:
    values = abnormal.to_numpy()
    row = abnormal.index.get_indexer(ev["day0"])
    col = abnormal.columns.get_indexer(ev["code"])
    keep = (row >= 0) & (col >= 0)
    ev, row, col = ev[keep].reset_index(drop=True), row[keep], col[keep]

    mat = np.full((len(ev), len(OFFSETS)), np.nan)
    for j, k in enumerate(OFFSETS):
        i = row + k
        ok = (i >= 0) & (i < len(values))
        mat[ok, j] = values[i[ok], col[ok]]
    for j, name in enumerate(WINDOWS[:len(OFFSETS)]):
        ev[name] = mat[:, j]
    for name, (a, b) in CAR_WINDOWS.items():
        # 창 안에 결측이 하나라도 있으면 NaN
        ev[name] = mat[:, OFFSETS.index(a):OFFSETS.index(b) + 1].sum(axis=1)
    return ev


def mean_t(daily: pd.Series) -> tuple:
    """날짜별 값 → 월평균 → 월평균의 평균과 t."""
    daily = daily.dropna()
    monthly = daily.groupby(daily.index.str[:7]).mean()
    if len(monthly) < 2:
        return np.nan, np.nan, len(monthly)
    return monthly.mean(), monthly.mean() / (monthly.std() / np.sqrt(len(monthly))), len(monthly)


def summarize(ev: pd.DataFrame, sample: str) -> tuple:
    """날짜마다 그룹별 평균을 낸 뒤 비교. pos−neg는 두 그룹이 모두 있는 날만."""
    rows, yearly = [], []
    for window in WINDOWS:
        wide = ev.groupby(["day0", "group"])[window].mean().unstack("group").reindex(columns=GROUPS)
        series = {g: wide[g] for g in GROUPS}
        series["pos-neg"] = wide["pos"] - wide["neg"]
        for group, s in series.items():
            mean, t, n_months = mean_t(s)
            rows.append((sample, window, group, mean, t, n_months))
        diff = series["pos-neg"].dropna()
        for year, v in diff.groupby(diff.index.str[:4]).mean().items():
            yearly.append((sample, window, int(year), v))
    return rows, yearly


def _setup_font():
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


def plot(table: pd.DataFrame) -> None:
    ko = _setup_font() is not None
    names = WINDOWS[:len(OFFSETS)]
    indexed = table.set_index(["sample", "window", "group"])["mean"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    fig.patch.set_facecolor("white")
    for group, (color, label) in GROUP_STYLE.items():
        ax1.plot(OFFSETS, [indexed[("all", w, group)] * 100 for w in names], color=color, lw=2, marker="o",
                 label=label if ko else group)
    ax1.set_ylabel("초과수익률 (%)" if ko else "abnormal return (%)", color=INK2)
    ax1.set_title("감성 그룹별 일간 초과수익률 (전체 기사)" if ko else "Daily abnormal return by sentiment (all)",
                  loc="left", fontsize=13, color=INK)
    for sample, (color, label) in SAMPLE_STYLE.items():
        ax2.plot(OFFSETS, [indexed[(sample, w, "pos-neg")] * 100 for w in names], color=color, lw=2, marker="o",
                 label=label if ko else sample)
    ax2.set_ylabel("긍정 - 부정 (%p)" if ko else "pos - neg (%p)", color=INK2)
    ax2.set_title("긍정 - 부정 차이 (표본별)" if ko else "pos - neg by sample", loc="left", fontsize=13, color=INK)
    ax2.set_xlabel("day0 기준 거래일 (day0: 기사 날짜, 휴장일 기사는 다음 거래일)" if ko else "trading days from day0",
                   color=INK2)
    ax2.set_xticks(OFFSETS)
    for ax in (ax1, ax2):
        ax.axhline(0, color=INK2, lw=1)
        ax.axvline(0, color=GRID, lw=1.5, ls="--")
        ax.legend(frameon=False, fontsize=10)
        _style(ax)
    fig.tight_layout()
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES_DIR / "event_study.png", dpi=200)
    plt.close(fig)


def stage_study() -> None:
    header("[study] 감성 그룹별 초과수익률 비교")
    if not LINKS_PATH.exists():
        raise SystemExit("links 단계를 먼저 실행하세요.")
    links = pd.read_csv(LINKS_PATH, dtype={"day0": str, "code": str})
    abnormal = load_abnormal_returns()

    rows, yearly, counts = [], [], []
    for sample, (holiday, price) in SAMPLES.items():
        ev = attach_returns(build_events(links, holiday, price), abnormal)
        for group in GROUPS:
            g = ev[ev["group"] == group]
            counts.append((sample, group, len(g), int(g["n"].sum()), int(g["d0"].notna().sum()),
                           int(g["d+1"].notna().sum())))
        r, y = summarize(ev, sample)
        rows += r
        yearly += y
        print(f"{sample}: 이벤트 {len(ev):,}개")

    table = pd.DataFrame(rows, columns=["sample", "window", "group", "mean", "t", "n_months"])
    counts = pd.DataFrame(counts, columns=["sample", "group", "n_events", "n_links", "n_valid_d0", "n_valid_d1"])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_DIR / "event_ar.csv", index=False)
    counts.to_csv(RESULTS_DIR / "event_counts.csv", index=False)
    pd.DataFrame(yearly, columns=["sample", "window", "year", "pos_minus_neg"]).to_csv(
        RESULTS_DIR / "pos_neg_by_year.csv", index=False)

    header("이벤트 수")
    print(counts.to_string(index=False))
    header("긍정 − 부정 초과수익률 차이 (%p) [괄호: 월평균 t]")
    diff = table[table["group"] == "pos-neg"]
    text = diff.apply(lambda r: f"{r['mean'] * 100:+.3f} ({r['t']:+.1f})", axis=1)
    print(diff.assign(v=text).pivot(index="window", columns="sample", values="v")
          .reindex(index=WINDOWS, columns=list(SAMPLES)).to_string())
    header("전체 기사: 그룹별 초과수익률 (%)")
    print((table[(table["sample"] == "all") & (table["group"] != "pos-neg")]
           .pivot(index="window", columns="group", values="mean").reindex(index=WINDOWS, columns=GROUPS) * 100)
          .to_string(float_format=lambda v: f"{v:+.3f}"))

    plot(table)
    print(f"\n저장 완료 -> {RESULTS_DIR}/, {IMAGES_DIR}/")


# ===========================================================================
# main
# ===========================================================================

STEPS = {"links": stage_links, "study": stage_study}


def main() -> None:
    chosen = [a for a in sys.argv[1:] if a in STEPS] or list(STEPS)
    for name in STEPS:
        if name in chosen:
            STEPS[name]()


if __name__ == "__main__":
    main()
