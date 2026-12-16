"""Publication and diagnostic plots for the gravity experiments."""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from gravity_trade.config import SEED

matplotlib.use("Agg")
COLORS = ["#156477", "#C45D38"]
# Resolution of saved figures. Wide grids and the large notebook heatmaps use
# less, which keeps the executed notebook below the 5 MB pre-commit limit.
FIGURE_DPI = 180
GRID_FIGURE_DPI = 150
HEATMAP_DPI = 140
# Heatmaps with more rows or columns than this get the larger canvas.
LARGE_MATRIX = 25
# Heatmap labels turn white on dark cells: above this absolute correlation,
# or above this share of the colour scale.
CORRELATION_DARK = 0.55
DARK_CELL_SHARE = 0.6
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
    "comcol": "Common coloniser",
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
        color=[COLORS[0], *([COLORS[1]] * (len(labels) - 2)), COLORS[0]],
    )
    for i, (height, bottom) in enumerate(zip(kept, bottoms, strict=True)):
        ax.text(
            i,
            (height + bottom) / 1e6 + 0.035,
            f"{'-' if 0 < i < len(labels) - 1 else ''}{height:,}",
            ha="center",
            fontsize=9,
        )
    ax.set(
        ylim=(0, totals[0] / 1e6 * 1.13),
        ylabel="Rows (millions)",
        title=f"Filtering leaves {totals[-1]:,} observed positive bilateral flows",
    )
    ax.tick_params(axis="x", labelrotation=12)
    fig.savefig(out / "cleaning_waterfall.png", dpi=FIGURE_DPI)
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
    fig.savefig(out / "gdp_gaps.png", dpi=FIGURE_DPI)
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
    correlation = observations.corr().iloc[0, 1]
    ax.set(
        xlabel=xlabel,
        ylabel=ylabel,
        title=f"Pearson r = {correlation:.3f} · {len(observations):,} matched rows",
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
    fig.savefig(out / "reciprocal_trade.png", dpi=FIGURE_DPI)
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
    fig.savefig(out / "mirror_trade.png", dpi=FIGURE_DPI)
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
                color="white" if abs(value) > CORRELATION_DARK else "black",
            )
    ax.set_title("GDP and population share more variation than distance and remoteness")
    fig.colorbar(color, ax=ax, label="Pearson correlation")
    fig.savefig(out / "feature_correlation.png", dpi=FIGURE_DPI)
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
        # Name each series inside its bar in the strongest (top) row.
        top = float(shown[column].iloc[-1])
        ax.text(
            0.01 if top >= 0 else -0.01,
            positions[-1] + offset,
            column.capitalize(),
            ha="left" if top >= 0 else "right",
            va="center",
            fontsize=8,
            color="white",
        )
    ax.set_yticks(positions, [label(name) for name in shown.index])
    ax.axvline(0, color="#667780", linewidth=0.8)
    ax.margins(x=0.15)
    strongest = table.index[0]
    ax.set(
        xlabel="Correlation with log exports (training pairs)",
        title=(
            "Strongest numeric correlate of log exports:\n"
            f"{label(strongest)} (Spearman {table.spearman.iloc[0]:.2f})"
        ),
    )
    fig.savefig(out / "target_correlation.png", dpi=FIGURE_DPI)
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
    fig.savefig(out / "distance_by_gdp.png", dpi=FIGURE_DPI)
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
    fig.savefig(out / "annual_composition.png", dpi=FIGURE_DPI)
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
    fig.savefig(out / "target_distribution.png", dpi=FIGURE_DPI)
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
    fig.savefig(out / "annual_target.png", dpi=FIGURE_DPI)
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
    fig.savefig(out / f"{name}.png", dpi=HEATMAP_DPI)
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
            ax.plot(centers, density, color=color, linestyle=style)
            if ax is axes.flat[0]:
                # Point from the empty left side to the left flank of each curve.
                peak = int(np.argmax(density))
                flank = int(np.argmin(np.abs(density[:peak] - density[peak] / 2)))
                ax.annotate(
                    legend,
                    (centers[flank], density[flank]),
                    xytext=(-5.6, density[peak] * (0.85 if style == "-" else 0.6)),
                    color=color,
                    fontsize=8,
                    va="center",
                    arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.7},
                )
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
    path = out / "measurement_densities.png"
    fig.savefig(path, dpi=GRID_FIGURE_DPI)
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
    width = 15 if matrix.shape[1] > LARGE_MATRIX else 9
    height = 13 if matrix.shape[0] > LARGE_MATRIX else 6
    fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
    cmap = plt.get_cmap("RdBu_r" if signed else "viridis").with_extremes(bad="#e5e9ed")
    heat = ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=-1 if signed else 0, vmax=1)
    ax.set_xticks(range(matrix.shape[1]), matrix.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(matrix.shape[0]), matrix.index, fontsize=7)
    ax.set_title(title)
    fig.colorbar(heat, ax=ax, label=color_label, shrink=0.8)
    fig.savefig(out / f"{name}.png", dpi=HEATMAP_DPI)
    plt.close(fig)


def concept_heatmaps(
    matrices: dict[str, pd.DataFrame], decisions: pd.Series, out: Path
) -> None:
    """Draw one association heatmap per concept.

    Args:
        matrices: Association matrices keyed by concept, from
            eda.concept_associations; attrs["measure"] names each measure.
        decisions: Modelling decision for each column.
        out: Directory that receives concept_associations.png.

    Returns:
        None.
    """
    rows = -(-len(matrices) // 4)
    fig, axes = plt.subplots(rows, 4, figsize=(19, 4.6 * rows), layout="constrained")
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
                color="white" if value > DARK_CELL_SHARE else "black",
            )
        names = list(matrix.columns)
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(
            range(len(names)), [f"{n}\n[{decisions[n]}]" for n in names], fontsize=8
        )
        ax.set_title(f"{group} ({matrix.attrs.get('measure', '')})", fontsize=10)
    for ax in axes.flat[len(matrices) :]:
        ax.axis("off")
    if heat is not None:
        fig.colorbar(
            heat, ax=axes, shrink=0.6, label="Spearman or bias-corrected Cramér's V"
        )
    fig.suptitle(
        "Versions of each concept: association in the study population", fontsize=13
    )
    fig.savefig(out / "concept_associations.png", dpi=HEATMAP_DPI)
    plt.close(fig)


def show(name: str, out: Path) -> None:
    """Display a saved figure inline in a Jupyter notebook.

    Args:
        name: File name of the figure, for example "target_distribution.png".
        out: Directory the figure was saved to.

    Returns:
        None.
    """
    # IPython is needed only inside a notebook, so it is imported on use.
    from IPython.display import Image, display

    display(Image(filename=str(out / name)))


def plot_predictions(
    actual: pd.Series, predictions: dict[str, np.ndarray], out: Path
) -> None:
    """Plot observed against predicted log exports using a shared count scale.

    Args:
        actual: Observed values in row order.
        predictions: Predicted values indexed by estimator name.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
    lo = min(float(actual.min()), *(float(pred.min()) for pred in predictions.values()))
    hi = max(float(actual.max()), *(float(pred.max()) for pred in predictions.values()))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    hexes = []
    for ax, (name, pred) in zip(axes, predictions.items(), strict=True):
        artist = ax.hexbin(
            actual, pred, gridsize=55, mincnt=1, cmap="viridis", extent=(lo, hi, lo, hi)
        )
        hexes.append(artist)
        ax.plot([lo, hi], [lo, hi], "--", color=COLORS[1], linewidth=1)
        ax.set(
            xlim=(lo, hi),
            ylim=(lo, hi),
            title=name,
            xlabel="Observed log exports",
            ylabel="Predicted log exports",
        )
    maximum = max(float(artist.get_array().max()) for artist in hexes)
    norm = LogNorm(vmin=1, vmax=max(maximum, 2))
    for artist in hexes:
        artist.set_norm(norm)
    fig.colorbar(hexes[-1], ax=axes, label="Observations per hexagon")
    errors = {
        name: float(np.sqrt(np.mean((pred - actual.to_numpy()) ** 2)))
        for name, pred in predictions.items()
    }
    winner = min(errors, key=lambda name: errors[name])
    fig.suptitle(f"{winner} gives the lowest held-out log RMSE ({errors[winner]:.2f})")
    fig.savefig(out / "predicted_actual.png", dpi=FIGURE_DPI)
    plt.close(fig)


def plot_pdp(grid: pd.DataFrame, out: Path, ice: pd.DataFrame | None = None) -> None:
    """Plot partial dependence on labeled predictors.

    Args:
        grid: Partial-dependence estimates on feature grids.
        out: Destination directory for generated tables or figures.
        ice: Optional individual response traces on those same grids.

    Returns:
        None.
    """
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.1), layout="constrained")

    for ax, (feature, rows) in zip(
        axes.flat, grid.groupby("feature", sort=False), strict=False
    ):
        if ice is not None:
            for _, curve in ice.loc[ice.feature.eq(feature)].groupby("observation"):
                ax.plot(
                    curve.value,
                    curve.prediction,
                    linewidth=0.8,
                    alpha=0.22,
                    color=COLORS[1],
                )
        endpoints = rows.groupby("model")["mean"].last()
        for name, group in rows.groupby("model", sort=False):
            color = COLORS[1] if name == "LGBM" else COLORS[0]
            values = pd.to_numeric(group.value, errors="coerce")
            numeric = values.notna().all()
            ax.plot(
                values if numeric else group.value,
                group["mean"],
                marker=".",
                color=color,
                linestyle="-" if numeric else "none",
            )
            if numeric:
                above = len(endpoints) == 1 or name == endpoints.idxmax()
                ax.annotate(
                    name,
                    (values.iloc[-1], group["mean"].iloc[-1]),
                    xytext=(0, 3 if above else -3),
                    textcoords="offset points",
                    fontsize=7,
                    color=color,
                    ha="right",
                    va="bottom" if above else "top",
                )
        if not numeric:
            ax.tick_params(axis="x", labelrotation=25)
        ax.set(xlabel=label(feature), ylabel="Mean predicted log exports")
    axes.flat[-1].axis("off")
    fig.suptitle("Mean predictions rise with both partners' GDP and fall with distance")
    fig.savefig(out / "pdp.png", dpi=FIGURE_DPI)
    plt.close(fig)


def plot_calibration(out: Path) -> None:
    """Plot mean observed against mean predicted exports in prediction bins.

    Args:
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
    calibration = pd.read_csv(out / "calibration.csv")
    fig, ax = plt.subplots(figsize=(5.2, 4.6), layout="constrained")
    bounds = (
        calibration[["actual", "prediction"]].min().min(),
        calibration[["actual", "prediction"]].max().max(),
    )
    ax.plot(bounds, bounds, "--", color="#667780", linewidth=1)
    gaps = {
        model: float((bins.actual - bins.prediction).abs().mean())
        for model, bins in calibration.groupby("model")
    }
    closer = min(gaps, key=lambda model: gaps[model])
    other = max(gaps, key=lambda model: gaps[model])
    for color, model in zip(COLORS, ("GLM", "LGBM"), strict=True):
        bins = calibration.loc[calibration.model.eq(model)]
        ax.plot(bins.prediction, bins.actual, marker=".", color=color)
        label_point = bins.iloc[
            round((len(bins) - 1) * (0.73 if model == "GLM" else 0.84))
        ]
        ax.annotate(
            model,
            (label_point.prediction, label_point.actual),
            textcoords="offset points",
            xytext=(-4, 8) if model == "GLM" else (8, -12),
            fontsize=8,
            color=color,
            ha="right" if model == "GLM" else "left",
        )
    ax.set(
        xlabel="Mean predicted log exports",
        ylabel="Mean observed log exports",
        title=(
            f"{closer} tracks the diagonal more closely\n"
            f"Mean gap per ventile: {gaps[closer]:.2f} vs {gaps[other]:.2f} log points"
        ),
    )
    fig.savefig(out / "calibration.png", dpi=FIGURE_DPI)
    plt.close(fig)


def plot_ale(out: Path) -> None:
    """Plot accumulated local effects of distance and of both remoteness inputs.

    The panels share one vertical scale, so the size of each effect can be
    compared directly. Remoteness is a LightGBM input only.

    Args:
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
    distance = pd.read_csv(out / "ale_distance.csv").rename(
        columns={"log_dist": "value"}
    )
    remoteness = pd.read_csv(out / "ale_remoteness.csv")
    panels = [
        ("log_dist", distance),
        *(
            (feature, remoteness.loc[remoteness.feature.eq(feature)])
            for feature in ("remoteness_o", "remoteness_d")
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True, layout="constrained")
    for ax, (feature, frame) in zip(axes, panels, strict=True):
        ax.axhline(0, color="#667780", linewidth=0.8, linestyle="--")
        for name, curve in frame.groupby("model", sort=False):
            color = COLORS[1] if name == "LGBM" else COLORS[0]
            ax.plot(curve.value, curve.effect, ".-", color=color)
            start = curve.iloc[0]
            ax.annotate(
                name,
                (start.value, start.effect),
                fontsize=8,
                color=color,
                textcoords="offset points",
                xytext=(4, 2 if name == "GLM" else -11),
            )
        ax.set(xlabel=label(feature))
    axes[0].set(ylabel="Centered effect on log exports")
    fig.suptitle("Accumulated local effects: distance and remoteness")
    fig.savefig(out / "ale.png", dpi=FIGURE_DPI)
    plt.close(fig)


def plot_lorenz(
    curves: dict[str, tuple[np.ndarray, np.ndarray]], gini: dict[str, float], out: Path
) -> None:
    """Plot concentration curves ranking held-out positive trade by predictions.

    Args:
        curves: Cumulative population and trade coordinates indexed by ranker.
        gini: Normalized Gini values indexed by ranker.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
    models = [name for name in curves if name != "Oracle"]
    best = max(models, key=lambda name: gini[name])
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    ax.plot([0, 1], [0, 1], "--", color="#76848c", linewidth=1)
    ax.annotate(
        f"Random · Gini {gini['Random']:.3f}",
        (0.64, 0.64),
        xytext=(0, 7),
        textcoords="offset points",
    )
    inset = ax.inset_axes((0.12, 0.55, 0.46, 0.40))
    for i, (name, (x, y)) in enumerate(curves.items()):
        color = (*COLORS, "#6D5597", "#383636")[i]
        ax.plot(x, y, color=color)
        inset.plot(x, y, color=color, linewidth=1.2)
        xx = (0.95, 0.94, 0.93, 0.92)[i]
        yy = np.interp(xx, x, y)
        ax.annotate(
            f"{name} · Gini {gini[name]:.3f}",
            xy=(xx, yy),
            xytext=(0.39, 0.37 - i * 0.065),
            fontsize=8.5,
            color=color,
            arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.65},
        )
    ax.set(
        xlabel="Cumulative share of observations (lowest rank first)",
        ylabel="Cumulative share of observed trade",
        title=f"{best} ranks held-out trade best (normalized Gini {gini[best]:.3f})",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    inset.set(
        xlim=(0.90, 0.99),
        ylim=(0, 0.25),
        xticks=[0.90, 0.94, 0.98],
        yticks=[0, 0.10, 0.20],
    )
    inset.tick_params(labelsize=7, length=2)
    inset.set_title("Zoom on the highest ranks", fontsize=8, pad=3)
    ax.add_patch(
        Rectangle((0.90, 0), 0.09, 0.25, fill=False, edgecolor="#76848c", alpha=0.5)
    )
    fig.savefig(out / "lorenz.png", dpi=FIGURE_DPI)
    plt.close(fig)


def plot_shap(
    values: np.ndarray, inputs: np.ndarray, names: list[str], out: Path
) -> None:
    """Draw a native LightGBM TreeSHAP beeswarm for the largest contributors.

    Args:
        values: TreeSHAP contributions in observation-by-feature order.
        inputs: Transformed input values aligned with the contributions.
        names: Encoded feature names in column order.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
    order = np.argsort(np.abs(values).mean(axis=0))[-12:]
    rng = np.random.default_rng(SEED)
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    scatter = None
    for y, feature in enumerate(order):
        contribution = values[:, feature]
        ranks = pd.Series(inputs[:, feature]).rank(pct=True).to_numpy()
        lo, hi = contribution.min(), contribution.max()
        bins = np.floor((contribution - lo) / max(hi - lo, 1e-12) * 22)
        offsets = np.zeros(len(contribution))
        for group in np.unique(bins):
            subset = np.flatnonzero(bins == group)
            offsets[rng.permutation(subset)] = (
                np.linspace(-0.27, 0.27, len(subset)) if len(subset) > 1 else 0
            )
        scatter = ax.scatter(
            contribution,
            y + offsets,
            c=ranks,
            cmap="coolwarm",
            vmin=0,
            vmax=1,
            s=9,
            alpha=0.7,
            edgecolors="none",
        )
    ax.set_yticks(
        range(len(order)), [label(names[i].split("__", 1)[-1]) for i in order]
    )
    ax.axvline(0, color="#76848c", linewidth=1)
    ax.set(
        xlabel="TreeSHAP contribution to predicted log exports",
        title="Local predictors of LightGBM trade estimates",
    )
    if scatter is not None:
        fig.colorbar(scatter, ax=ax, label="Input value percentile")
    fig.savefig(out / "shap_beeswarm.png", dpi=FIGURE_DPI)
    plt.close(fig)


def plot_learning_curve(trace: pd.DataFrame, markers: pd.DataFrame, out: Path) -> None:
    """Plot both losses and the stopping thresholds on the replayed fold.

    Args:
        trace: Iteration-wise fit and validation losses.
        markers: Early-stopping decisions replayed from the loss trace.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
    fig, (full, zoom) = plt.subplots(1, 2, figsize=(10.5, 4.5), layout="constrained")
    for color, column, title in zip(
        COLORS,
        ("train_mse", "validation_mse"),
        ("Fit rows", "Stopping validation"),
        strict=True,
    ):
        full.plot(trace.iteration, trace[column], color=color, linewidth=1.5)
        endpoint = trace.iloc[-1]
        full.annotate(
            title,
            (endpoint.iteration, endpoint[column]),
            textcoords="offset points",
            xytext=(-4, 6),
            ha="right",
            color=color,
            fontsize=8,
        )
    full.set(
        xlabel="Boosting iteration",
        ylabel="Log-trade MSE",
        title="Full training and validation losses",
    )
    begin = max(1, int(markers.stopping_iteration.min()) - 250)
    late = trace.loc[trace.iteration.ge(begin)]
    zoom.plot(late.iteration, late.validation_mse, color=COLORS[1], linewidth=1.6)
    cap = int(trace.iteration.iloc[-1])
    for i, marker in enumerate(markers.itertuples()):
        position = int(marker.stopping_iteration)
        event = "cap at" if position == cap else "stop at"
        align_right = position - begin > (cap - begin) * 0.30
        color = "#52636c" if i else "#77443a"
        zoom.axvline(position, color=color, linestyle=":" if i else "--", linewidth=1)
        zoom.annotate(
            f"Δ={float(marker.min_delta):g} · {event} {position:,}",
            (position, 0.93 - 0.08 * i),
            xycoords=zoom.get_xaxis_transform(),
            xytext=(-5 if align_right else 5, 0),
            textcoords="offset points",
            fontsize=8,
            ha="right" if align_right else "left",
            va="top",
            color=color,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )
    zoom.set(
        xlabel="Boosting iteration",
        ylabel="Validation log-trade MSE",
        title="Validation loss after each stopping decision",
    )
    zoom.margins(y=0.23)
    fig.savefig(out / "learning_curve.png", dpi=FIGURE_DPI)
    plt.close(fig)


def plot_search_history(trials: pd.DataFrame, out: Path) -> None:
    """Plot each Optuna trial's score and the best complete score so far.

    Args:
        trials: Trial table from ``tuning.trial_history``.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
    fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    for state, marker, color, text in (
        ("COMPLETE", "o", COLORS[0], "complete"),
        ("PRUNED", "x", "#8a979d", "pruned: mean of the folds reached"),
    ):
        shown = trials.loc[trials.state.eq(state)]
        ax.scatter(shown.trial, shown.cv_mse, marker=marker, color=color)
        if len(shown):
            first = shown.iloc[0]
            ax.annotate(
                text,
                (first.trial, first.cv_mse),
                xytext=(7, 0),
                textcoords="offset points",
                va="center",
                color=color,
                fontsize=8,
            )
    ax.step(trials.trial, trials.best_so_far, where="post", color=COLORS[1])
    last = trials.iloc[-1]
    ax.annotate(
        "best complete score so far",
        (last.trial, last.best_so_far),
        xytext=(0, -5),
        textcoords="offset points",
        ha="right",
        va="top",
        color=COLORS[1],
        fontsize=8,
    )
    best = trials.loc[trials.state.eq("COMPLETE")].nsmallest(1, "cv_mse").iloc[0]
    pruned = int(trials.state.eq("PRUNED").sum())
    ax.set(
        xlabel="Optuna trial",
        ylabel="Grouped CV log-trade MSE",
        title=(
            f"LightGBM search: best CV MSE {best.cv_mse:.3f} at trial {int(best.trial)}"
            f"; {pruned} of {len(trials)} trials pruned"
        ),
    )
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.margins(y=0.12)
    fig.savefig(out / "search_history.png", dpi=GRID_FIGURE_DPI)
    plt.close(fig)


def plot_year_errors(errors: pd.DataFrame, out: Path) -> None:
    """Plot each model's holdout MSE by year.

    Args:
        errors: Holdout MSE by year, with one ``GLM_mse`` and one ``LGBM_mse`` column.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    for color, name in zip(COLORS, ("GLM", "LGBM"), strict=True):
        ax.plot(errors.index, errors[f"{name}_mse"], marker="o", color=color)
        ax.annotate(
            name,
            (errors.index[-1], errors[f"{name}_mse"].iloc[-1]),
            textcoords="offset points",
            xytext=(6, 0),
            va="center",
            color=color,
            fontsize=8,
        )
    lgbm_wins = int(errors.LGBM_mse.lt(errors.GLM_mse).sum())
    leader, wins = (
        ("LightGBM", lgbm_wins)
        if 2 * lgbm_wins >= len(errors)
        else ("The GLM", len(errors) - lgbm_wins)
    )
    ax.set(
        xlabel="Year",
        ylabel="Holdout log-trade MSE",
        title=(
            f"{leader} has the lower test-pair error in {wins} of {len(errors)} years"
        ),
    )
    ax.margins(x=0.09)
    fig.savefig(out / "year_errors.png", dpi=GRID_FIGURE_DPI)
    plt.close(fig)


def plot_cell_errors(errors: pd.DataFrame, out: Path) -> None:
    """Draw each model's holdout MSE in cells of distance by exporter GDP.

    Args:
        errors: Holdout MSE indexed by ``distance_bin`` and ``exporter_gdp_bin``
            intervals of log distance and log exporter GDP, with one ``GLM_mse``
            and one ``LGBM_mse`` column.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
    grids = {
        name: errors[f"{name}_mse"].unstack("distance_bin").sort_index(ascending=False)
        for name in ("GLM", "LGBM")
    }
    columns = grids["GLM"].columns
    distance_labels = [
        f"{np.exp(max(b.left, 0)):,.0f}–{np.exp(b.right):,.0f}" for b in columns
    ]
    rows = len(grids["GLM"])
    gdp_labels = [
        f"Q{rows - i}"
        + (" largest" if i == 0 else " smallest" if i == rows - 1 else "")
        for i in range(rows)
    ]
    upper = max(float(grid.to_numpy().max()) for grid in grids.values())
    lower_cells = int((grids["LGBM"] < grids["GLM"]).to_numpy().sum())
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True, layout="constrained")
    for ax, (name, grid) in zip(axes, grids.items(), strict=True):
        image = ax.imshow(
            grid.to_numpy(), cmap="YlOrRd", vmin=0, vmax=upper, aspect="auto"
        )
        for (i, j), value in np.ndenumerate(grid.to_numpy()):
            ax.text(
                j,
                i,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if value > DARK_CELL_SHARE * upper else "black",
            )
        ax.set_xticks(range(len(columns)), distance_labels, rotation=30, ha="right")
        ax.set_yticks(range(rows), gdp_labels)
        ax.set(
            title="LightGBM" if name == "LGBM" else name,
            xlabel="Bilateral distance, km",
        )
    axes[0].set_ylabel("Exporter GDP quintile")
    fig.colorbar(image, ax=axes, shrink=0.85, label="Holdout log-trade MSE")
    fig.suptitle(
        f"LightGBM has the lower test-pair error in {lower_cells} of "
        f"{grids['GLM'].size} cells"
    )
    fig.savefig(out / "cell_errors.png", dpi=GRID_FIGURE_DPI)
    plt.close(fig)
