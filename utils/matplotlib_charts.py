"""
Matplotlib chart generator with zoom functionality.

This module provides a comprehensive chart generator using matplotlib
with advanced zoom effects and publication-quality formatting.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.transforms import TransformedBbox, blended_transform_factory
from mpl_toolkits.axes_grid1.inset_locator import (
    BboxConnector,
    BboxConnectorPatch,
    BboxPatch,
)
from typing import List, Union, Optional, Tuple


def connected_box(
    bbox1, bbox2, loc1a, loc2a, loc1b, loc2b, prop_lines, prop_patches=None
):
    """Create connected boxes for zoom effect visualization."""
    if prop_patches is None:
        prop_patches = {
            **prop_lines,
            "alpha": prop_lines.get("alpha", 1) * 0.2,
            "clip_on": False,
        }

    c1 = BboxConnector(
        bbox1, bbox2, loc1=loc1a, loc2=loc2a, clip_on=False, **prop_lines
    )
    c2 = BboxConnector(
        bbox1, bbox2, loc1=loc1b, loc2=loc2b, clip_on=False, **prop_lines
    )

    bbox_patch1 = BboxPatch(bbox1, **prop_patches)
    bbox_patch2 = BboxPatch(bbox2, **prop_patches)

    p = BboxConnectorPatch(
        bbox1,
        bbox2,
        loc1a=loc1a,
        loc2a=loc2a,
        loc1b=loc1b,
        loc2b=loc2b,
        clip_on=False,
        **prop_patches,
    )

    return c1, c2, bbox_patch1, bbox_patch2, p


def zoom_effect(ax1, ax2, **kwargs):
    """
    Create visual zoom effect connecting two axes.

    Parameters
    ----------
    ax1: matplotlib.axes.Axes
        Zoom axis (smaller, upper)
    ax2: matplotlib.axes.Axes
        Main axis (larger, lower)
    **kwargs: dict
        Line properties for connections
    """
    tt = ax1.transScale + (ax1.transLimits + ax2.transAxes)
    trans = blended_transform_factory(ax2.transData, tt)

    mybbox1 = ax1.bbox
    mybbox2 = TransformedBbox(ax1.viewLim, trans)

    prop_patches = {**kwargs, "ec": "none", "alpha": 0.2}

    c1, c2, bbox_patch1, bbox_patch2, p = connected_box(
        mybbox1,
        mybbox2,
        loc1a=3,
        loc2a=2,
        loc1b=4,
        loc2b=1,
        prop_lines=kwargs,
        prop_patches=prop_patches,
    )

    ax1.add_patch(bbox_patch1)
    ax2.add_patch(bbox_patch2)
    ax2.add_patch(c1)
    ax2.add_patch(c2)
    ax2.add_patch(p)

    return c1, c2, bbox_patch1, bbox_patch2, p


def hourly_to_daily(x: List[float]) -> List[float]:
    """
    Extract daily time series from hourly time series.

    Parameters
    ----------
    x: List[float]
        Hourly time series data

    Returns
    -------
    List[float]
        Daily time series (24-hour averages)
    """
    N = 24
    return [sum(x[N * i : N * (i + 1)]) / N for i in range(len(x) // N)]


class MatplotlibChartGenerator:
    """
    Matplotlib chart generator with zoom functionality.
    Maintains compatibility with interactive Plotly chart structure.
    """

    def __init__(
        self,
        nome_arquivo: str = "chart",
        cores: Optional[List[str]] = None,
        salvar_resultados: bool = False,
        pasta_saida: str = "charts",
    ) -> None:
        """
        Initialize the chart generator.

        Parameters
        ----------
        nome_arquivo: str
            Base name for saved files
        cores: Optional[List[str]]
            Custom color list (default: matplotlib colors)
        salvar_resultados: bool
            Whether to save charts to file
        pasta_saida: str
            Directory to save charts
        """

        plt.rcParams.update(
            {
                "font.family": "sans-serif",
                "font.sans-serif": [
                    "Helvetica",
                    "Arial",
                    "DejaVu Sans",
                    "Liberation Sans",
                ],
                "font.size": 18,
                "axes.titlesize": 24,
                "axes.labelsize": 20,
                "xtick.labelsize": 18,
                "ytick.labelsize": 18,
                "legend.fontsize": 18,
                "figure.titlesize": 26,
                "lines.linewidth": 3.0,
                "grid.alpha": 0.3,
                "axes.grid": True,
                "figure.dpi": 100,
                "savefig.dpi": 300,
                "savefig.bbox": "tight",
                "savefig.format": "pdf",
            }
        )

        self.nome_arquivo = nome_arquivo
        self.salvar_resultados = salvar_resultados
        self.pasta_saida = pasta_saida

        self.cores_padrao = (
            cores
            if cores
            else [
                "#1f77b4",
                "#ff7f0e",
                "#2ca02c",
                "#d62728",
                "#9467bd",
                "#8c564b",
                "#e377c2",
                "#7f7f7f",
                "#bcbd22",
                "#17becf",
            ]
        )

        if self.salvar_resultados and not os.path.exists(self.pasta_saida):
            os.makedirs(self.pasta_saida, exist_ok=True)

    def grafico_linha(
        self,
        x: List[Union[int, float]],
        y: List[Union[int, float]],
        nome_eixo_x: str,
        nome_eixo_y: str,
        titulo: str = "",
        nome_legenda: str = "",
        salvar_como: str = "",
        figsize: Tuple[int, int] = (10, 6),
    ) -> plt.Figure:
        """
        Create a simple line chart.

        Parameters
        ----------
        x: List[Union[int, float]]
            X-axis values
        y: List[Union[int, float]]
            Y-axis values
        nome_eixo_x: str
            X-axis label
        nome_eixo_y: str
            Y-axis label
        titulo: str
            Chart title
        nome_legenda: str
            Legend name
        salvar_como: str
            Filename to save (without extension)
        figsize: Tuple[int, int]
            Figure size (width, height)

        Returns
        -------
        plt.Figure
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)

        ax.plot(x, y, color=self.cores_padrao[0], label=nome_legenda, linewidth=3)

        ax.set_xlabel(nome_eixo_x, fontsize=20, fontweight="bold")
        ax.set_ylabel(nome_eixo_y, fontsize=20, fontweight="bold")
        ax.tick_params(axis="both", which="major", labelsize=18)

        if nome_legenda:
            ax.legend(fontsize=18)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if self.salvar_resultados and salvar_como:
            plt.savefig(
                os.path.join(self.pasta_saida, f"{salvar_como}.pdf"),
                format="pdf",
                bbox_inches="tight",
            )

        plt.show()
        return fig

    def grafico_multiplas_linhas(
        self,
        x: List[Union[int, float]],
        y: List[List[Union[int, float]]],
        nome_eixo_x: str,
        nome_eixo_y: str,
        titulo: str = "",
        nome_legenda: List[str] = [],
        linha_tracejada: List[int] = [],
        salvar_como: str = "",
        figsize: Tuple[int, int] = (12, 10),
    ) -> plt.Figure:
        """
        Create a chart with multiple lines.

        Parameters
        ----------
        x: List[Union[int, float]]
            X-axis values (common to all lines)
        y: List[List[Union[int, float]]]
            List of lists with Y-axis values for each line
        nome_eixo_x: str
            X-axis label
        nome_eixo_y: str
            Y-axis label
        titulo: str
            Chart title
        nome_legenda: List[str]
            List with legend names
        linha_tracejada: List[int]
            List with indices of lines that should be dashed (1-indexed)
        salvar_como: str
            Filename to save (without extension)
        figsize: Tuple[int, int]
            Figure size (width, height)

        Returns
        -------
        plt.Figure
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)

        for i, y_data in enumerate(y):

            linestyle = "--" if (i + 1) in linha_tracejada else "-"
            cor = self.cores_padrao[i % len(self.cores_padrao)]

            legenda = nome_legenda[i] if i < len(nome_legenda) else f"Series {i+1}"

            ax.plot(
                x, y_data, color=cor, linestyle=linestyle, label=legenda, linewidth=3
            )

        ax.set_xlabel(nome_eixo_x, fontsize=20, fontweight="bold")
        ax.set_ylabel(nome_eixo_y, fontsize=20, fontweight="bold")
        ax.tick_params(axis="both", which="major", labelsize=18)

        if nome_legenda or any(nome_legenda):
            ax.legend(fontsize=18)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if self.salvar_resultados and salvar_como:
            plt.savefig(
                os.path.join(self.pasta_saida, f"{salvar_como}.pdf"),
                format="pdf",
                bbox_inches="tight",
            )

        plt.show()
        return fig

    def grafico_com_zoom(
        self,
        x: List[Union[int, float]],
        y: List[List[Union[int, float]]],
        nome_eixo_x: str,
        nome_eixo_y: str,
        titulo: str = "",
        nome_legenda: List[str] = [],
        linha_tracejada: List[int] = [],
        zoom_xlim: Optional[Tuple[Union[int, float], Union[int, float]]] = None,
        zoom_ylim: Optional[Tuple[Union[int, float], Union[int, float]]] = None,
        salvar_como: str = "",
        figsize: Tuple[int, int] = (12, 10),
        altura_zoom: float = 0.3,
    ) -> plt.Figure:
        """
        Create a chart with multiple lines and zoom area.

        Parameters
        ----------
        x: List[Union[int, float]]
            X-axis values (common to all lines)
        y: List[List[Union[int, float]]]
            List of lists with Y-axis values for each line
        nome_eixo_x: str
            X-axis label
        nome_eixo_y: str
            Y-axis label
        titulo: str
            Chart title
        nome_legenda: List[str]
            List with legend names
        linha_tracejada: List[int]
            List with indices of lines that should be dashed (1-indexed)
        zoom_xlim: Optional[Tuple[Union[int, float], Union[int, float]]]
            Zoom limits on X-axis (min, max)
        zoom_ylim: Optional[Tuple[Union[int, float], Union[int, float]]]
            Zoom limits on Y-axis (min, max)
        salvar_como: str
            Filename to save (without extension)
        figsize: Tuple[int, int]
            Figure size (width, height)
        altura_zoom: float
            Height proportion for zoom chart (0-1)

        Returns
        -------
        plt.Figure
            Matplotlib figure
        """

        if zoom_xlim is None:
            x_min, x_max = min(x), max(x)
            x_range = x_max - x_min
            zoom_start = x_min + x_range * 0.4
            zoom_end = x_min + x_range * 0.6
            zoom_xlim = (zoom_start, zoom_end)

        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(
            2, 1, height_ratios=[altura_zoom, 1 - altura_zoom], hspace=0.1
        )
        ax_zoom = fig.add_subplot(gs[0])
        ax_main = fig.add_subplot(gs[1])

        for i, y_data in enumerate(y):

            linestyle = "--" if (i + 1) in linha_tracejada else "-"
            cor = self.cores_padrao[i % len(self.cores_padrao)]

            legenda = nome_legenda[i] if i < len(nome_legenda) else f"Series {i+1}"

            ax_main.plot(
                x, y_data, color=cor, linestyle=linestyle, label=legenda, linewidth=3
            )

            ax_zoom.plot(x, y_data, color=cor, linestyle=linestyle, linewidth=3)

        ax_main.set_xlabel(nome_eixo_x, fontsize=20, fontweight="bold")
        ax_main.set_ylabel(nome_eixo_y, fontsize=20, fontweight="bold")
        ax_main.tick_params(axis="both", which="major", labelsize=18)
        ax_main.grid(True, alpha=0.3)
        if nome_legenda or any(nome_legenda):
            ax_main.legend(loc="upper left", fontsize=18)

        ax_zoom.set_xlim(zoom_xlim)
        if zoom_ylim:
            ax_zoom.set_ylim(zoom_ylim)
        ax_zoom.tick_params(axis="both", which="major", labelsize=16)
        ax_zoom.grid(True, alpha=0.3)

        zoom_effect(ax_zoom, ax_main, color="gray", linewidth=1)

        plt.tight_layout()

        if self.salvar_resultados and salvar_como:
            plt.savefig(
                os.path.join(self.pasta_saida, f"{salvar_como}.pdf"),
                format="pdf",
                bbox_inches="tight",
            )

        plt.show()
        return fig

    def grafico_linha_com_zoom(
        self,
        x: List[Union[int, float]],
        y: List[Union[int, float]],
        nome_eixo_x: str,
        nome_eixo_y: str,
        titulo: str = "",
        nome_legenda: str = "",
        zoom_xlim: Optional[Tuple[Union[int, float], Union[int, float]]] = None,
        zoom_ylim: Optional[Tuple[Union[int, float], Union[int, float]]] = None,
        salvar_como: str = "",
        figsize: Tuple[int, int] = (12, 10),
        altura_zoom: float = 0.3,
    ) -> plt.Figure:
        """
        Create a simple line chart with zoom area.

        Parameters
        ----------
        x: List[Union[int, float]]
            X-axis values
        y: List[Union[int, float]]
            Y-axis values
        nome_eixo_x: str
            X-axis label
        nome_eixo_y: str
            Y-axis label
        titulo: str
            Chart title
        nome_legenda: str
            Legend name
        zoom_xlim: Optional[Tuple[Union[int, float], Union[int, float]]]
            Zoom limits on X-axis (min, max)
        zoom_ylim: Optional[Tuple[Union[int, float], Union[int, float]]]
            Zoom limits on Y-axis (min, max)
        salvar_como: str
            Filename to save (without extension)
        figsize: Tuple[int, int]
            Figure size (width, height)
        altura_zoom: float
            Height proportion for zoom chart (0-1)

        Returns
        -------
        plt.Figure
            Matplotlib figure
        """
        return self.grafico_com_zoom(
            x=x,
            y=[y],
            nome_eixo_x=nome_eixo_x,
            nome_eixo_y=nome_eixo_y,
            titulo=titulo,
            nome_legenda=[nome_legenda] if nome_legenda else [],
            zoom_xlim=zoom_xlim,
            zoom_ylim=zoom_ylim,
            salvar_como=salvar_como,
            figsize=figsize,
            altura_zoom=altura_zoom,
        )
