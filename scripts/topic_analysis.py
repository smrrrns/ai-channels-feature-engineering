"""Расчеты тематической вовлеченности и проверок устойчивости."""

import numpy as np
import pandas as pd
from itertools import combinations
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

CHANNEL = "channel_username"
ER = "engagement_rate"
RANK_FIELDS = [ER, "log_er", "adjusted"]
TOPICS = {
    0: "Регулирование",
    1: "Кино и YouTube",
    2: "Наука и ИИ",
    3: "Университет",
    4: "Apple",
    5: "Новости",
    6: "Интерактив",
    7: "Тренды ИИ",
    8: "Игры",
    9: "Наука и ИИ",
    10: "ИИ-инструменты",
    11: "Telegram",
    12: "Кибербезопасность",
    13: "Финансы",
    14: "Авто",
    15: "IT-образование",
}
FOCUS = ["Регулирование", "Telegram", "Университет", "Наука и ИИ", "Apple"]
SEED = 42
REPEATS = 2000
SUPPORT = [1, 5, 20]
FIXED_PAIR_CHANNELS = ["d_code", "naebnet"]


def center(d, field):
    return d[field] - d.groupby(CHANNEL)[field].transform("mean")


def ratings(d):
    d = d.assign(adjusted=center(d, "log_er"))
    out = d.groupby("topic").agg(
        posts=(ER, "size"),
        channels=(CHANNEL, "nunique"),
        engagement_rate=(ER, "mean"),
        log_er=("log_er", "mean"),
        adjusted=("adjusted", "mean"),
    )
    for field in RANK_FIELDS:
        out[f"rank_{field}"] = (
            out[field].rank(ascending=False, method="min").astype(int)
        )
    return out.sort_values("rank_adjusted")


def coverage(d):
    core = d.assign(adjusted=center(d, "log_er"))
    out = core.groupby([CHANNEL, "topic"]).agg(
        posts=(ER, "size"),
        er=(ER, "mean"),
        log_er=("log_er", "mean"),
        adjusted=("adjusted", "mean"),
    )
    grid = pd.MultiIndex.from_product(
        [sorted(d[CHANNEL].unique()), sorted(d.topic.unique())],
        names=[CHANNEL, "topic"],
    )
    out = out.reindex(grid)
    out["posts"] = out.posts.fillna(0).astype(int)
    out["share_of_topic"] = out.posts / out.groupby("topic").posts.transform(
        "sum"
    )
    out["share_of_channel"] = out.posts / out.groupby(CHANNEL).posts.transform(
        "sum"
    )
    return out.reset_index()


def percentile(values):
    valid = np.isfinite(values)
    return (
        (*np.quantile(values[valid], [0.025, 0.975]), int(valid.sum()))
        if valid.any()
        else (np.nan, np.nan, 0)
    )


def pair_overlap(d):
    rows = []
    for a, b in combinations(FOCUS, 2):
        for channel, sub in d.groupby(CHANNEL):
            x = sub.loc[sub.topic.eq(a), "log_er"]
            y = sub.loc[sub.topic.eq(b), "log_er"]
            rows.append(
                {
                    "a": a,
                    "b": b,
                    CHANNEL: channel,
                    "posts_a": len(x),
                    "posts_b": len(y),
                    "mean_a": x.mean(),
                    "mean_b": y.mean(),
                    "difference": x.mean() - y.mean(),
                }
            )
    return pd.DataFrame(rows)


def pair_comparison(d, overlap, with_intervals=True):
    a, b = FOCUS[:2]
    first_pair = overlap.loc[overlap.a.eq(a) & overlap.b.eq(b)]
    rows = []
    available = first_pair[["posts_a", "posts_b"]].min(axis=1)
    policies = [
        (f"threshold_{n}", n, first_pair.loc[available.ge(n)]) for n in SUPPORT
    ]
    fixed = first_pair.loc[
        first_pair[CHANNEL].isin(FIXED_PAIR_CHANNELS) & available.ge(1)
    ]
    if len(fixed) == len(FIXED_PAIR_CHANNELS):
        policies.append(("fixed_d_code_naebnet", 1, fixed))
    for policy, threshold, keep in policies:
        rng = np.random.default_rng(SEED)
        draws = np.zeros(REPEATS)
        if with_intervals and len(keep):
            for channel in keep[CHANNEL]:
                sub = d.loc[d[CHANNEL].eq(channel)]
                for topic, sign in ((a, 1), (b, -1)):
                    values = sub.loc[sub.topic.eq(topic), "log_er"].to_numpy()
                    indices = rng.integers(
                        len(values), size=(REPEATS, len(values))
                    )
                    draws += sign * values[indices].mean(axis=1) / len(keep)
            lo, hi, valid = percentile(draws)
        else:
            lo, hi, valid = np.nan, np.nan, 0
        rows.append(
            {
                "selection": policy,
                "min_posts_each": threshold,
                "channels": len(keep),
                "channel_ids": " | ".join(keep[CHANNEL]),
                "posts_a": keep.posts_a.sum(),
                "posts_b": keep.posts_b.sum(),
                "estimate": keep.difference.mean(),
                "ci_low": lo,
                "ci_high": hi,
                "valid_repeats": valid,
            }
        )
    return pd.DataFrame(rows)


def time_and_views(d):
    d = d.copy()
    d["published"] = pd.to_datetime(d.post_datetime, errors="raise")
    d["observed_naive"] = pd.to_datetime(d.scraped_at, errors="raise")
    # Both timestamps are interpreted as Moscow time for this conditional sensitivity check.
    d["age_hours_if_moscow"] = (
        d.observed_naive - d.published
    ).dt.total_seconds() / 3600
    d["log_views"] = np.log(d.views)
    channel_views = d.groupby(CHANNEL).log_views
    median = channel_views.transform("median")
    mad = (d.log_views - median).abs().groupby(d[CHANNEL]).transform("median")
    d["views_robust_z"] = (d.log_views - median) / (
        1.4826 * mad.where(mad.gt(0))
    )
    d["high_views"] = d.views_robust_z.gt(3.5)

    time_rows = []
    for channel, posts in d.sort_values(["published", "post_id"]).groupby(
        CHANNEL
    ):
        age = posts.age_hours_if_moscow
        log_er = posts.log_er
        months = posts.published.dt.to_period("M")
        residual = log_er - log_er.groupby(months).transform("mean")
        # Use overlapping adjacent pairs in publication order, without inventing regular spacing.
        time_rows.append(
            dict(
                channel_username=channel,
                posts=len(posts),
                first_publication=posts.published.min(),
                last_publication=posts.published.max(),
                first_scrape=posts.observed_naive.min(),
                last_scrape=posts.observed_naive.max(),
                missing_age=int(age.isna().sum()),
                negative_age=int(age.lt(0).sum()),
                age_min_hours=age.min(),
                age_q25_hours=age.quantile(0.25),
                age_median_hours=age.median(),
                age_q75_hours=age.quantile(0.75),
                age_max_hours=age.max(),
                age_under_48h=int(age.lt(48).sum()),
                age_under_7d=int(age.lt(168).sum()),
                age_vs_publication_time_spearman=age.corr(
                    posts.published.rank(), method="spearman"
                ),
                age_vs_views_spearman=age.corr(posts.views, method="spearman"),
                age_vs_er_spearman=age.corr(posts[ER], method="spearman"),
                lag1_log_er=log_er.autocorr(),
                lag1_month_demeaned_log_er=residual.autocorr(),
                median_publication_gap_hours=posts.published.diff()
                .dt.total_seconds()
                .median()
                / 3600,
                high_views=int(posts.high_views.sum()),
            )
        )
    cases = d[
        [
            "channel_username",
            "post_id",
            "topic",
            "published",
            "age_hours_if_moscow",
            "views",
            "views_robust_z",
            "forwards",
            "total_reactions",
            ER,
            "high_views",
        ]
    ].copy()
    cases["channel_median_views"] = d.groupby(CHANNEL).views.transform(
        "median"
    )
    cases["channel_forwards_percentile"] = d.groupby(CHANNEL).forwards.rank(
        pct=True
    )
    cases["without_48h_if_moscow"] = d.age_hours_if_moscow.ge(48)
    cases["without_7d_if_moscow"] = d.age_hours_if_moscow.ge(168)
    cases["before_last_two_dates"] = d.published.lt("2025-11-30")
    windows = {
        "all_posts": d,
        "age_at_least_48h_if_moscow": d.loc[d.age_hours_if_moscow.ge(48)],
        "age_at_least_7d_if_moscow": d.loc[d.age_hours_if_moscow.ge(168)],
        "published_before_2025-11-30": d.loc[d.published.lt("2025-11-30")],
        "without_high_views": d.loc[~d.high_views],
        "age_at_least_7d_without_high_views_if_moscow": d.loc[
            d.age_hours_if_moscow.ge(168) & ~d.high_views
        ],
    }
    for start, end in zip(
        ["2024-12-01", "2025-03-01", "2025-06-01", "2025-09-01"],
        ["2025-03-01", "2025-06-01", "2025-09-01", "2025-12-02"],
    ):
        windows[f"calendar_{start}_to_{end}_exclusive"] = d.loc[
            d.published.ge(start) & d.published.lt(end)
        ]
    return d, pd.DataFrame(time_rows), cases, windows


def three_ratings(posts):
    row = ratings(posts)
    nonempty = coverage(posts).query("posts > 0")
    row["equal_channels"] = nonempty.groupby("topic")["adjusted"].mean()
    row["rank_equal_channels"] = row["equal_channels"].rank(
        ascending=False, method="min"
    ).astype(int)
    return row


def safe_ratio(total, count):
    return np.divide(
        total, count, out=np.full(total.shape, np.nan), where=count > 0
    )


def topic_scores(count, er, log_er):
    channel_avg = safe_ratio(log_er.sum(axis=2), count.sum(axis=2))
    centered = log_er - np.nan_to_num(channel_avg)[:, :, None] * count
    total_count = count.sum(axis=1)
    pairs = safe_ratio(centered, count)
    return dict(
        raw=100 * safe_ratio(er.sum(axis=1), total_count),
        posts=1000 * safe_ratio(centered.sum(axis=1), total_count),
        channels=1000
        * safe_ratio(np.nansum(pairs, axis=1), (count > 0).sum(axis=1)),
    )




def bootstrap_ranks(posts, sizes=(3, 7, 14)):
    topic_id = pd.Categorical(posts.topic)
    channel_id = pd.Categorical(posts[CHANNEL])
    shape = (len(channel_id.categories), len(topic_id.categories))
    elapsed = (posts.published.dt.normalize() - posts.published.min().normalize()).dt.days
    reference = ratings(posts).reindex(topic_id.categories)
    reference_channels = (
        coverage(posts)
        .query("posts>0")
        .groupby("topic")
        .adjusted.mean()
        .reindex(topic_id.categories)
    )
    rank_rows = []
    for days in sizes:
        block = pd.Categorical(elapsed // days)
        blocks = len(block.categories)
        arrays = []
        for value in (np.ones(len(posts)), posts.engagement_rate, posts.log_er):
            totals = np.zeros((blocks, *shape))
            np.add.at(
                totals, (block.codes, channel_id.codes, topic_id.codes), value
            )
            arrays.append(totals)
        point = topic_scores(*(a.sum(axis=0, keepdims=True) for a in arrays))
        np.testing.assert_allclose(
            point["raw"][0], 100 * reference.engagement_rate, atol=1e-12
        )
        np.testing.assert_allclose(
            point["posts"][0], 1000 * reference.adjusted, atol=1e-12
        )
        np.testing.assert_allclose(
            point["channels"][0], 1000 * reference_channels, atol=1e-12
        )
        rng = np.random.default_rng(42)
        weights = rng.multinomial(blocks, np.full(blocks, 1 / blocks), size=5000)
        with threadpool_limits(limits=1):
            replicas = topic_scores(
                *(
                    (weights @ a.reshape(blocks, -1)).reshape(-1, *shape)
                    for a in arrays
                )
            )
        for metric, values in replicas.items():
            ranks = rankdata(-values, axis=1, method="min", nan_policy="omit")
            point_ranks = rankdata(-point[metric][0], method="min")
            for j, topic in enumerate(topic_id.categories):
                eligible = np.isfinite(values[:, j])
                low, high = np.percentile(values[eligible, j], [2.5, 97.5])
                rep_ranks = ranks[eligible, j]
                rank_low, rank_high = np.quantile(
                    rep_ranks, [0.025, 0.975], method="inverted_cdf"
                )
                rank_rows.append(
                    dict(
                        days=days,
                        blocks=blocks,
                        metric=metric,
                        topic=topic,
                        value=point[metric][0, j],
                        low=low,
                        high=high,
                        rank=int(point_ranks[j]),
                        rank_low=int(rank_low),
                        rank_high=int(rank_high),
                        top3=np.mean(rep_ranks <= 3),
                        coverage=eligible.mean(),
                    )
                )
    topic_intervals = pd.DataFrame(rank_rows)
    return topic_intervals
