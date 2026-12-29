"""Common format of the figures: all the panels share one axes box, and three panels span the text width."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from oe.solution import FIGURES

CELL_W, CELL_H = 4.5, 3.75                               # size of a panel with its margins, in inches
WIDE_CELL_W = 1.5*CELL_W                                  # two wide panels span the width of three panels
LEFT, BOTTOM, WIDTH, HEIGHT = 0.80, 0.62, 2.85, 2.60     # axes box inside a panel, in inches

KAPPA_PLUS, KAPPA_MINUS = r"$\kappa^{1,+}$", r"$\kappa^{1,-}$"
MU_LABEL = r"$\mu$"
PAIR = r"$(\kappa^{1,+},\kappa^{1,-})$"
IMBALANCE = r"Imbalance $\kappa^{1,+}-\kappa^{1,-}$"


def set_style():
    matplotlib.rcdefaults()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "font.size": 13,
        "axes.titlesize": 13, "axes.labelsize": 13, "xtick.labelsize": 11.5, "ytick.labelsize": 11.5,
        "legend.fontsize": 11.5, "pdf.fonttype": 42, "ps.fonttype": 42})


def _light_coolwarm():
    colors = plt.get_cmap("coolwarm")(np.linspace(0, 1, 256))
    colors[:, :3] = 0.9*colors[:, :3] + 0.1
    return ListedColormap(colors)


COLORMAP = _light_coolwarm()


def panels(n_rows, n_cols, extra_width=0.0, cell_width=CELL_W):
    """Figure with n_rows x n_cols panels (a 2D array of axes); extra_width is left free on the right for a legend.

    All the panels have the same height and margins. Those of the paths in time are wider (cell_width=WIDE_CELL_W).
    """
    w, h = n_cols*cell_width + extra_width, n_rows*CELL_H
    fig = plt.figure(figsize=(w, h))
    width = WIDTH + cell_width - CELL_W
    axes = [[fig.add_axes([(j*cell_width + LEFT)/w, ((n_rows - 1 - i)*CELL_H + BOTTOM)/h, width/w, HEIGHT/h])
             for j in range(n_cols)] for i in range(n_rows)]
    return fig, np.array(axes)


def contour(fig, ax, x, y, values, title, xlabel, ylabel, top=None):
    """Filled contours with 20 levels between 0 and top, and a colour bar."""
    top = float(values.max()) if top is None else top
    image = ax.contourf(x, y, values, levels=np.linspace(0, top if top > 1e-9 else 1.0, 21), cmap=COLORMAP)
    box, (w, h) = ax.get_position(), fig.get_size_inches()
    bar = fig.colorbar(image, cax=fig.add_axes([box.x1 + 0.15/w, box.y0 + 0.2*HEIGHT/h, 0.13/w, 0.6*HEIGHT/h]))
    bar.locator = matplotlib.ticker.MaxNLocator(6)
    bar.update_ticks()
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)


LABEL_STYLE = dict(ha="center", va="center", fontsize=12, fontweight="bold",
                   bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))


def name_regions(ax, labels, fontsize=11, zorder=1.9):
    """Write the names of the regions, by default below the curves; labels = [(text, x, y), ...]."""
    for text, x, y in labels:
        ax.text(x, y, text, zorder=zorder, **{**LABEL_STYLE, "fontsize": fontsize})


def two_sided(ax, imbalance, below, above, **style):
    """Threshold against the imbalance: `below` at the positive values `imbalance`, `above` at the opposite values."""
    label = style.pop("label", None)
    ax.plot(imbalance, below, label=label, **style)
    ax.plot(-np.asarray(imbalance), above, **style)


REGION_LABELS = [("sell", -2.7, 0.93), ("wait", -3.4, 0.25), ("wait", 3.4, 0.56), ("sell", 2.2, 0.08)]


def format_imbalance_axis(ax, title, labels=REGION_LABELS):
    ax.axvline(0, color="0.35", lw=1, ls="--")
    name_regions(ax, labels)
    ax.set(title=title, xlabel=IMBALANCE, ylabel=MU_LABEL, xlim=(-5.4, 5.4), ylim=(-0.03, 1.05),
           xticks=[-4, -2, 0, 2, 4])
    ax.grid(alpha=0.4)


def save(fig, name, **options):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES/f"{name}.pdf", metadata={"CreationDate": None}, **options)
    plt.close(fig)
    print(f"figures/{name}.pdf", flush=True)
