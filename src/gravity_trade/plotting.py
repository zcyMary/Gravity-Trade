"""Publication and diagnostic plots for the gravity experiments."""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from gravity_trade.preprocessing import CORE

matplotlib.use("Agg")
COLORS = ["#156477", "#C45D38"]
LABELS = {
    "log_gdp_o_lag": "Exporter GDP, log, t−1",
    "log_gdp_d_lag": "Importer GDP, log, t−1",
    "log_pop_o_lag": "Exporter population, log, t−1",
    "log_pop_d_lag": "Importer population, log, t−1",
    "log_dist": "Bilateral distance, log km",
    "tradeflow_baci": "BACI exports, thousand USD",
    "dist": "Bilateral distance, km",
    "gdp_o": "Exporter GDP",
    "gdp_d": "Importer GDP",
    "pop_o": "Exporter population",
    "pop_d": "Importer population",
    "remoteness_o": "Exporter remoteness, weighted log km",
    "remoteness_d": "Importer remoteness, weighted log km",
    "diplo_disagreement": "UN voting disagreement",
    "comrelig": "Common religion",
    "comlang_off": "Common official language",
    "contig": "Shared border",
    "col45": "Colonial relationship after 1945",
    "comcol": "Common colonizer",
    "comlang_ethno": "Shared ethnolinguistic language",
    "sibling_ever": "Shared polity in the past",
    "sibling": "Same polity today",
    "col_dep": "Colonial dependency today",
    "heg_o": "Exporter was the coloniser",
    "heg_d": "Importer was the coloniser",
    "comleg_posttrans": "Common legal origin after transition",
    "comleg_pretrans": "Common legal origin before transition",
    "fta_wto": "WTO-recorded trade agreement",
    # CEPII V202211 ships these codes in its Label_legal_new CSV files.
    "legal_new_o_1.0": "Exporter legal origin: French civil law",
    "legal_new_o_2.0": "Exporter legal origin: British common law",
    "legal_new_o_3.0": "Exporter legal origin: German civil law",
    "legal_new_o_4.0": "Exporter legal origin: Scandinavian law",
    "legal_new_o_5.0": "Exporter legal origin: Socialist law",
    "legal_new_d_1.0": "Importer legal origin: French civil law",
    "legal_new_d_2.0": "Importer legal origin: British common law",
    "legal_new_d_3.0": "Importer legal origin: German civil law",
    "legal_new_d_4.0": "Importer legal origin: Scandinavian law",
    "legal_new_d_5.0": "Importer legal origin: Socialist law",
    # legal_old codes, matched to legal_new through countries in both versions.
    "legal_old_o_1.0": "Exporter pre-transition legal origin: French civil law",
    "legal_old_o_2.0": "Exporter pre-transition legal origin: Socialist law",
    "legal_old_o_3.0": "Exporter pre-transition legal origin: British common law",
    "legal_old_o_4.0": "Exporter pre-transition legal origin: German civil law",
    "legal_old_o_5.0": "Exporter pre-transition legal origin: Scandinavian law",
    "legal_old_d_1.0": "Importer pre-transition legal origin: French civil law",
    "legal_old_d_2.0": "Importer pre-transition legal origin: Socialist law",
    "legal_old_d_3.0": "Importer pre-transition legal origin: British common law",
    "legal_old_d_4.0": "Importer pre-transition legal origin: German civil law",
    "legal_old_d_5.0": "Importer pre-transition legal origin: Scandinavian law",
    "year": "Trade year",
    "gatt_o": "Exporter in GATT",
    "wto_o": "Exporter in WTO",
    "eu_o": "Exporter in EU",
    "gatt_d": "Importer in GATT",
    "wto_d": "Importer in WTO",
    "eu_d": "Importer in EU",
}


def label(feature: str) -> str:
    """Return a reader-facing feature label.

    Args:
        feature: Name of the single predictor being diagnosed.

    Returns:
        Human-readable axis label.
    """
    return LABELS.get(feature, feature.replace("_", " ").capitalize())


def eda(data: pd.DataFrame, out: Path) -> None:
    """Plot target distributions and binned gravity relationships.

    Args:
        data: Input observations in the format described above.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    levels = data.tradeflow_baci / 1000
    edges = np.geomspace(levels.min(), levels.max(), 51)
    axes[0, 0].hist(levels, bins=edges, color=COLORS[0])
    axes[0, 0].set(
        xscale="log",
        xlabel="BACI exports, USD millions (log axis)",
        ylabel="Rows per logarithmic bin",
        title="Exports span many orders of magnitude",
    )
    axes[0, 1].hist(data.log_trade, bins=60, color=COLORS[0])
    axes[0, 1].set(xlabel="Natural log of BACI exports", ylabel="Rows")
    slopes = {}
    for ax, x, label in (
        (axes[1, 0], data.log_dist, "Log distance (km)"),
        (axes[1, 1], data[CORE[:2]].sum(axis=1), "Log product of lagged GDPs"),
    ):
        valid = pd.DataFrame({"x": x, "y": data.log_trade}).dropna()
        bins = valid.groupby(
            pd.qcut(valid.x, 25, duplicates="drop"), observed=True
        ).mean()
        ax.scatter(bins.x, bins.y, s=18, color=COLORS[1])
        ax.set(xlabel=label, ylabel="Mean log exports")
        slopes[label] = np.polyfit(valid.x, valid.y, 1)[0]
    change = 100 * np.expm1(slopes["Log distance (km)"] * np.log(2))
    axes[1, 0].set_title(
        f"Double the distance, {abs(change):.0f}% less trade (bivariate)"
        if change < 0
        else f"Double the distance, {change:.0f}% more trade (bivariate)"
    )
    axes[1, 1].set_title("Larger economies trade more")
    axes[0, 1].set_title("Log exports cluster near the median")
    fig.savefig(out / "eda.png", dpi=180)
    plt.close(fig)
    pd.Series(slopes, name="univariate_slope").to_csv(out / "eda_slopes.csv")
    data.groupby("year").size().rename("rows").to_csv(out / "coverage.csv")
    data_quality(data, out)


def data_quality(data: pd.DataFrame, out: Path) -> None:
    """Plot remaining predictor missingness and the small-value trade tail.

    Args:
        data: Input observations in the format described above.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
    missing = data.drop(columns=["tradeflow_baci", "log_trade"]).isna().mean() * 100
    missing = missing.loc[missing.ge(0.05)].nlargest(12).sort_values()
    tiny = 100 * data.tradeflow_baci.lt(1).mean()
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    bars = left.barh([label(name) for name in missing.index], missing, color=COLORS[0])
    left.bar_label(bars, fmt="%.2f%%", padding=4, fontsize=8)
    left.set(
        xlabel="Missing observations (%)",
        title="Political and historical covariate gaps",
        xlim=(0, max(missing.max(), 1) * 1.23) if len(missing) else (0, 1),
    )
    counts = data.tradeflow_baci.groupby(
        pd.cut(
            data.tradeflow_baci,
            bins=[0, 0.1, 1, 10, np.inf],
            right=False,
            labels=["Under $100", r"\$100–\$999", r"\$1,000–\$9,999", "$10,000+"],
        ),
        observed=False,
    ).size()
    shares = counts / len(data) * 100
    bands = right.barh(
        shares.index.astype(str), shares, color=[COLORS[1]] * 2 + [COLORS[0]] * 2
    )
    right.bar_label(bands, fmt="%.2f%%", padding=4, fontsize=8)
    right.invert_yaxis()
    right.set(
        xlabel="Share of positive trade observations (%)",
        title=f"{tiny:.1f}% of recorded flows are under $1,000",
        xlim=(0, 105),
    )
    fig.savefig(out / "data_quality.png", dpi=180)
    plt.close(fig)


def missingness_heatmap(coverage: pd.DataFrame, out: Path) -> None:
    """Show raw missingness by year, with start-up reporting gaps visible.

    Args:
        coverage: Matrix of missing percentages with variables in rows and years in
            columns.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    color = ax.imshow(coverage, aspect="auto", vmin=0, vmax=100, cmap="cividis")
    ax.set_xticks(range(0, len(coverage.columns), 3), coverage.columns[::3])
    names = {"tradeflow_baci": "BACI trade", "gdp_o": "Exporter GDP"}
    measures = {"cost": "cost", "proc": "procedures", "time": "time"}
    for field, name in measures.items():
        for side, country in (("o", "Exporter"), ("d", "Importer")):
            names[f"entry_{field}_{side}"] = f"{country} start-up {name}"
    ax.set_yticks(
        range(len(coverage)), [names.get(key, label(key)) for key in coverage.index]
    )
    ax.set(
        xlabel="Trade year",
        title="Business start-up measures have limited year coverage",
    )
    fig.colorbar(color, ax=ax, label="Missing observations (%)")
    fig.savefig(out / "missingness_year.png", dpi=180)
    plt.close(fig)


def cleaning_waterfall(audit: pd.Series, out: Path) -> None:
    """Plot count losses at each filter and the remaining model sample.

    Args:
        audit: Sequential sample counts recorded at cleaning stages.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
    labels = [
        "Input years",
        "Existing cross-border",
        "Target years",
        "Positive BACI",
        "Positive lagged GDP",
        "Final sample",
    ]
    totals = audit.to_numpy(dtype=int)
    kept = [totals[0], *(-np.diff(totals)), totals[-1]]
    bottoms = [0, *totals[1:], 0]
    fig, ax = plt.subplots(figsize=(10, 4.3), layout="constrained")
    ax.bar(
        labels,
        np.array(kept) / 1e6,
        bottom=np.array(bottoms) / 1e6,
        color=[COLORS[0], *([COLORS[1]] * 4), COLORS[0]],
    )
    for i, (height, bottom) in enumerate(zip(kept, bottoms, strict=True)):
        ax.text(
            i,
            (height + bottom) / 1e6 + 0.035,
            f"{'-' if 0 < i < 5 else ''}{height:,}",
            ha="center",
            fontsize=9,
        )
    ax.set(
        ylim=(0, totals[0] / 1e6 * 1.13),
        ylabel="Rows (millions)",
        title=f"Filtering leaves {totals[-1]:,} observed positive bilateral flows",
    )
    ax.tick_params(axis="x", labelrotation=12)
    fig.savefig(out / "cleaning_waterfall.png", dpi=180)
    plt.close(fig)


def gdp_gap_plot(by_economy: pd.DataFrame, out: Path, top: int = 15) -> None:
    """Plot the economies whose missing lagged GDP removes the most flows.

    Args:
        by_economy: Removed rows per economy with the years affected.
        out: Destination directory for generated tables or figures.
        top: Number of economies shown.

    Returns:
        None.
    """
    shown = by_economy.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.6), layout="constrained")
    bars = ax.barh(shown.index, shown.rows, color=COLORS[1])
    ax.bar_label(
        bars,
        labels=[
            f"{rows:,} · {first}–{last} ({years} years)"
            for rows, first, last, years in zip(
                shown.rows, shown.first_year, shown.last_year, shown.years, strict=True
            )
        ],
        padding=3,
        fontsize=8,
    )
    ax.margins(x=0.38)
    ax.set(
        xlabel="Positive flows removed · first–last affected year (years affected)",
        title=f"Top {len(shown)} of {len(by_economy)} economies lacking lagged GDP",
    )
    fig.savefig(out / "gdp_gaps.png", dpi=180)
    plt.close(fig)


def _scatter_panel(
    ax: Axes, x: pd.Series, y: pd.Series, xlabel: str, ylabel: str
) -> None:
    """Scatter two log trade measures against the 45-degree line.

    At most 12,000 matched rows are drawn; the correlation in the title uses
    all matched rows.

    Args:
        ax: Matplotlib axis receiving the chart.
        x: Values on the horizontal axis.
        y: Values on the vertical axis, aligned with x.
        xlabel: Horizontal-axis label.
        ylabel: Vertical-axis label.

    Returns:
        None.
    """
    from gravity_trade.model_training import SEED

    observations = pd.concat([x, y], axis=1).dropna()
    shown = observations.sample(min(12000, len(observations)), random_state=SEED)
    lo, hi = observations.min().min(), observations.max().max()
    ax.scatter(
        shown.iloc[:, 0],
        shown.iloc[:, 1],
        s=4,
        alpha=0.16,
        color=COLORS[0],
        rasterized=True,
    )
    ax.plot([lo, hi], [lo, hi], "--", linewidth=1, color=COLORS[1])
    ax.set(
        xlabel=xlabel,
        ylabel=ylabel,
        title=f"Pearson r = {observations.corr().iloc[0, 1]:.3f} · {len(observations):,} matched rows",
    )


def reciprocal_scatter(pairs: pd.DataFrame, out: Path) -> None:
    """Plot A-to-B against B-to-A log exports in the same pair-year.

    Args:
        pairs: Pair-years with both positive trade directions observed.
        out: Destination directory for the figure.

    Returns:
        None.
    """
    fig, ax = plt.subplots(figsize=(6.5, 5.2), layout="constrained")
    _scatter_panel(
        ax,
        pairs.a_to_b,
        pairs.b_to_a,
        "A → B, log BACI exports",
        "B → A, log BACI exports",
    )
    subtitle = ax.get_title()
    ax.set_title("")
    ax.set_title(
        "Opposite-direction trade is correlated within pair-years",
        loc="left",
        fontsize=12,
        pad=25,
    )
    ax.text(
        0,
        1.016,
        subtitle,
        transform=ax.transAxes,
        fontsize=9,
        color="#4b6670",
        ha="left",
        va="bottom",
    )
    fig.savefig(out / "reciprocal_trade.png", dpi=180)
    plt.close(fig)


def mirror_scatter(mirrors: pd.DataFrame, out: Path) -> None:
    """Plot BACI against same-year Comtrade and IMF reports of the same flow.

    Args:
        mirrors: Positive BACI and exporter/importer Comtrade and IMF amounts in logs.
        out: Destination directory for the figure.

    Returns:
        None.
    """
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.4), layout="constrained")
    for row, (source, label) in enumerate((("comtrade", "Comtrade"), ("imf", "IMF"))):
        for ax, side, name in zip(
            axes[row], ("o", "d"), ("Exporter", "Importer"), strict=True
        ):
            _scatter_panel(
                ax,
                mirrors[f"tradeflow_{source}_{side}"],
                mirrors.tradeflow_baci,
                f"{name}-reported {label}, log",
                "BACI exports, log",
            )
    fig.suptitle("Contemporary declarations closely track the prediction target")
    fig.savefig(out / "mirror_trade.png", dpi=180)
    plt.close(fig)


def category_plot(binary: pd.DataFrame, out: Path) -> None:
    """Plot descriptive mean log-trade contrasts for binary indicators.

    Args:
        binary: Binary contrasts and subgroup counts.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
    fig, ax = plt.subplots(figsize=(8, 6.8), layout="constrained")
    ordered = binary.sort_values("contrast")
    bars = ax.barh(
        [label(name) for name in ordered.feature], ordered.contrast, color=COLORS[0]
    )
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    ax.set(xlabel="Mean log trade, yes minus no")
    ax.axvline(0, color="#667780", linewidth=0.8)
    ax.margins(x=0.2)
    fig.suptitle("Mean exports differ across binary trade links")
    fig.savefig(out / "category_effects.png", dpi=180)
    plt.close(fig)


def feature_correlation(matrix: pd.DataFrame, out: Path) -> None:
    """Visualize correlations among paired size and geographic inputs.

    Args:
        matrix: Pairwise feature correlations.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    color = ax.imshow(matrix, cmap="RdBu", vmin=-1, vmax=1)
    names = [label(name).replace(", weighted log km", "") for name in matrix.columns]
    indices = range(len(names))
    ax.set_xticks(indices, names, rotation=35, ha="right")
    ax.set_yticks(indices, names)
    for i, row in enumerate(matrix.to_numpy()):
        for j, value in enumerate(row):
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if abs(value) > 0.55 else "black",
            )
    ax.set_title("GDP and population share more variation than distance and remoteness")
    fig.colorbar(color, ax=ax, label="Pearson correlation")
    fig.savefig(out / "feature_correlation.png", dpi=180)
    plt.close(fig)


def plot_target_correlation(table: pd.DataFrame, out: Path) -> None:
    """Plot Pearson and Spearman correlations of predictors with log exports.

    Args:
        table: Correlations returned by target_correlation.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
    shown = table.iloc[::-1]
    positions = np.arange(len(shown))
    fig, ax = plt.subplots(figsize=(8.5, 5.6), layout="constrained")
    for offset, column, color in (
        (0.2, "pearson", COLORS[0]),
        (-0.2, "spearman", COLORS[1]),
    ):
        bars = ax.barh(
            positions + offset,
            shown[column],
            height=0.38,
            color=color,
            label=column.capitalize(),
        )
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    ax.set_yticks(positions, [label(name) for name in shown.index])
    ax.axvline(0, color="#667780", linewidth=0.8)
    ax.margins(x=0.15)
    ax.legend(loc="lower right")
    ax.set(
        xlabel="Correlation with log exports (training pairs)",
        title="Correlation of numeric predictors with log exports",
    )
    fig.savefig(out / "target_correlation.png", dpi=180)
    plt.close(fig)


def plot_conditioned_distance(summary: pd.DataFrame, out: Path) -> None:
    """Draw the pooled and GDP-conditional distance relationships.

    Args:
        summary: Binned means and sample sizes for the plotted training groups.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
    fig, ax = plt.subplots(figsize=(10, 5.2), layout="constrained")
    labels = ("Pooled", "Low GDP product", "Middle GDP product", "High GDP product")
    for title, color in zip(labels, ("#242f36", *COLORS, "#7564a4"), strict=True):
        values = summary.loc[summary.gdp_group.eq(title)].sort_values("distance_km")
        ax.plot(
            values.distance_km,
            values["mean"],
            ".-",
            color=color,
            linewidth=2 if title == "Pooled" else 1.2,
        )
        last = values.iloc[-1]
        ax.annotate(
            title,
            (last.distance_km, last["mean"]),
            fontsize=8,
            color=color,
            textcoords="offset points",
            xytext=(5, 1),
        )
    ax.axvspan(8500, 10000, color="#70868f", alpha=0.13)
    ax.set(
        xlabel="Distance (km) · common training bins",
        ylabel="Mean log exports",
        title="Distance and exports within lagged GDP-product tertiles",
    )
    ax.margins(x=0.13)
    ax.set_xlim(left=0, right=summary.distance_km.max() * 1.18)
    fig.savefig(out / "distance_by_gdp.png", dpi=180)
    plt.close(fig)


def plot_annual_composition(annual: pd.DataFrame, out: Path) -> None:
    """Draw changes in sample coverage and log exports.

    Args:
        annual: Year-indexed counts and log-trade means.
        out: Destination directory for the plot.

    Returns:
        None.
    """
    fig, (rows, pairs, trade) = plt.subplots(
        3, 1, sharex=True, figsize=(9, 7), layout="constrained"
    )
    for ax, column, title in (
        (rows, "observations", "Directed trade observations"),
        (pairs, "pairs", "Undirected country pairs"),
    ):
        ax.plot(
            annual.index, annual[column], color=COLORS[0], marker=".", linewidth=1.5
        )
        ax.set_ylabel(title)
        ax.yaxis.set_major_formatter("{x:,.0f}")
    for column, title, color in (
        ("mean_log_trade", "All observations", "#242f36"),
        ("previously_observed_mean", "Pair seen earlier", COLORS[0]),
        ("first_observed_mean", "Pair first seen in this year", COLORS[1]),
    ):
        series = annual[column].dropna()
        trade.plot(series.index, series, color=color, marker=".", linewidth=1.4)
        trade.annotate(
            title,
            (series.index[-1], series.iloc[-1]),
            xytext=(5, 0),
            textcoords="offset points",
            color=color,
            fontsize=8,
            va="center"
            if column == "first_observed_mean"
            else ("bottom" if column == "previously_observed_mean" else "top"),
        )
    trade.set(xlabel="Trade year", ylabel="Mean log exports", xlim=(1995.5, 2026))
    trade.set_xticks([1996, 2000, 2005, 2010, 2015, 2020])
    fig.suptitle("Pairs first observed after 1996 tend to trade less", fontsize=13)
    fig.savefig(out / "annual_composition.png", dpi=180)
    plt.close(fig)


def plot_feature_outliers(data: pd.DataFrame, features: list[str], out: Path) -> None:
    """Show logged predictor distributions with their full observed ranges.

    Args:
        data: Cleaned observations with logged gravity features.
        features: Columns to plot.
        out: Destination directory for the plot.

    Returns:
        None.
    """
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.7), layout="constrained")
    for ax, feature in zip(axes.flat, features, strict=False):
        values = data[feature].dropna()
        ax.hist(values, bins=50, color=COLORS[0])
        for quantile in values.quantile([0.01, 0.99]):
            ax.axvline(quantile, color=COLORS[1], linewidth=1, linestyle="--")
        ax.set(xlabel=label(feature), ylabel="Rows")
        ax.ticklabel_format(axis="y", style="plain")
    for ax in list(axes.flat)[len(features) :]:
        ax.set_visible(False)
    fig.suptitle(
        "Logged size and distance distributions · dashed lines at the 1st and 99th percentiles"
    )
    fig.savefig(out / "feature_outliers.png", dpi=180)
    plt.close(fig)


def target_distribution(target: pd.Series, out: Path) -> None:
    """Plot positive BACI exports in levels and in natural logs.

    Args:
        target: Raw BACI values; only positive values are plotted.
        out: Destination directory for the figure.

    Returns:
        None.
    """
    positive = target[target.gt(0)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    axes[0].hist(positive / 1e6, bins=45, color=COLORS[0])
    axes[0].set(
        xlabel="Positive BACI exports (USD billions)",
        ylabel="Rows",
        yscale="log",
        title=f"Levels: skewness {positive.skew():.0f}",
    )
    axes[1].hist(np.log(positive), bins=45, color=COLORS[0])
    axes[1].set(
        xlabel="Natural log of BACI exports (thousand USD)",
        ylabel="Rows",
        title=f"Logs: skewness {np.log(positive).skew():.2f}",
    )
    fig.suptitle("Exports are extremely right-skewed; the log is close to symmetric")
    fig.savefig(out / "target_distribution.png", dpi=180)
    plt.close(fig)


def plot_annual_target(annual: pd.DataFrame, out: Path) -> None:
    """Plot the yearly share of missing BACI and total positive trade.

    Args:
        annual: Table returned by eda.annual_target.
        out: Destination directory for the figure.

    Returns:
        None.
    """
    fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True, layout="constrained")
    axes[0].plot(annual.index, annual.missing_pct, color=COLORS[1], marker="o", ms=3)
    axes[0].set(
        ylabel="Missing BACI (%)", title="BACI coverage and total trade by year"
    )
    axes[1].plot(
        annual.index, annual.positive_total / 1e9, color=COLORS[0], marker="o", ms=3
    )
    axes[1].set(xlabel="Year", ylabel="Positive trade (USD trillions)")
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.savefig(out / "annual_target.png", dpi=180)
    plt.close(fig)


def missingness_matrix(
    coverage: pd.DataFrame, out: Path, name: str, title: str
) -> None:
    """Plot percent missing for every column in every year.

    Args:
        coverage: Percent missing with columns in rows and years in columns.
        out: Destination directory for the figure.
        name: File stem for the figure.
        title: Figure title.

    Returns:
        None.
    """
    fig, ax = plt.subplots(
        figsize=(12, max(4, 0.26 * len(coverage))), layout="constrained"
    )
    heat = ax.imshow(coverage, aspect="auto", vmin=0, vmax=100, cmap="cividis")
    ax.set_xticks(
        range(len(coverage.columns)), coverage.columns, rotation=90, fontsize=9
    )
    ax.set_yticks(range(len(coverage.index)), coverage.index, fontsize=9)
    ax.set(xlabel="Year", ylabel="CEPII source column", title=title)
    fig.colorbar(heat, ax=ax, label="Missing observations (%)", shrink=0.6)
    fig.savefig(out / f"{name}.png", dpi=140)
    plt.close(fig)


def _center_and_scale(values: np.ndarray) -> np.ndarray:
    """Center values on their median and divide by the interquartile range.

    The standard deviation replaces a zero interquartile range.

    Args:
        values: Observed values.

    Returns:
        Standardized values.
    """
    q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
    spread = q3 - q1 if q3 > q1 else values.std()
    return (values - median) / (spread if spread > 0 else 1)


def measurement_densities(frame: pd.DataFrame, columns: list[str], out: Path) -> Path:
    """Overlay smoothed densities of each column in levels and in signed logs.

    Both curves are centered on their median and scaled by their interquartile
    range, so their shapes are comparable; the signed log
    sign(x) * ln(1 + |x|) keeps zeros. The view is zoomed to ±6 units.

    Args:
        frame: Observations holding the columns.
        columns: Continuous columns, at most nine.
        out: Destination directory for the figure.

    Returns:
        Path of the saved figure.
    """
    kernel = np.exp(-0.5 * (np.arange(-8, 9) / 2) ** 2)
    kernel /= kernel.sum()
    edges = np.linspace(-10, 10, 201)
    centers = (edges[:-1] + edges[1:]) / 2
    rows = int(np.ceil(len(columns) / 3))
    fig, axes = plt.subplots(
        rows, 3, figsize=(12, 3.1 * rows), layout="constrained", squeeze=False
    )
    for ax, name in zip(axes.flat, columns, strict=False):
        values = frame[name].dropna().to_numpy(dtype=float)
        for observed, color, style, legend in (
            (values, COLORS[0], "-", "Original"),
            (
                np.sign(values) * np.log1p(np.abs(values)),
                COLORS[1],
                "--",
                "Signed log1p",
            ),
        ):
            counts, _ = np.histogram(_center_and_scale(observed), bins=edges)
            density = np.convolve(
                counts / (len(observed) * (edges[1] - edges[0])), kernel, mode="same"
            )
            ax.plot(centers, density, color=color, linestyle=style, label=legend)
        ax.set(
            title=label(name),
            xlabel="Centered and scaled value",
            ylabel="Density",
            xlim=(-6, 6),
            ylim=(0, None),
        )
        ax.grid(axis="y", alpha=0.18)
    for ax in list(axes.flat)[len(columns) :]:
        ax.set_visible(False)
    handles, legends = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, legends, loc="outside upper center", ncol=2, frameon=False)
    path = out / "measurement_densities.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def association_heatmap(
    matrix: pd.DataFrame,
    out: Path,
    name: str,
    title: str,
    color_label: str,
    signed: bool = False,
) -> None:
    """Plot a pairwise association matrix, blank where undefined.

    Args:
        matrix: Pairwise association values.
        out: Destination directory for the figure.
        name: File stem for the figure.
        title: Figure title.
        color_label: Colour bar label.
        signed: Use a diverging scale from -1 to 1 instead of 0 to 1.

    Returns:
        None.
    """
    width = 15 if matrix.shape[1] > 25 else 9
    height = 13 if matrix.shape[0] > 25 else 6
    fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
    cmap = plt.get_cmap("RdBu_r" if signed else "viridis").with_extremes(bad="#e5e9ed")
    heat = ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=-1 if signed else 0, vmax=1)
    ax.set_xticks(range(matrix.shape[1]), matrix.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(matrix.shape[0]), matrix.index, fontsize=7)
    ax.set_title(title)
    fig.colorbar(heat, ax=ax, label=color_label, shrink=0.8)
    fig.savefig(out / f"{name}.png", dpi=140)
    plt.close(fig)


def concept_heatmaps(
    matrices: dict[str, pd.DataFrame], decisions: pd.Series, out: Path
) -> None:
    """Draw one Cramér's V heatmap per categorical concept.

    Args:
        matrices: Cramér's V matrices keyed by concept, from
            eda.concept_associations.
        decisions: Modelling decision for each column.
        out: Directory that receives concept_associations.png.

    Returns:
        None.
    """
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    heat = None
    for ax, (group, matrix) in zip(axes.flat, matrices.items(), strict=False):
        values = matrix.to_numpy(dtype=float)
        heat = ax.imshow(values, vmin=0, vmax=1, cmap="Blues")
        for i, j in np.ndindex(values.shape):
            value = values[i, j]
            ax.text(
                j,
                i,
                "–" if np.isnan(value) else f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if value > 0.6 else "black",
            )
        names = list(matrix.columns)
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(
            range(len(names)), [f"{n}\n[{decisions[n]}]" for n in names], fontsize=8
        )
        ax.set_title(group, fontsize=10)
    for ax in axes.flat[len(matrices) :]:
        ax.axis("off")
    if heat is not None:
        fig.colorbar(
            heat, ax=axes.flat[-1], fraction=0.5, label="Bias-corrected Cramér's V"
        )
    fig.suptitle(
        "Versions of each categorical concept: association in the study population",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(out / "concept_associations.png", dpi=130)
    plt.close(fig)


def show(name: str, out: Path) -> None:
    """Display a saved figure inline in a Jupyter notebook.

    Args:
        name: File name of the figure, for example "target_distribution.png".
        out: Directory the figure was saved to.

    Returns:
        None.
    """
    from IPython.display import Image, display

    display(Image(filename=str(out / name)))
