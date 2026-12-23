"""t-SNE of the contrastive embeddings kept in prediction files, one panel per model."""

from __future__ import annotations

import math

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from pydantic import Field
from sklearn.manifold import TSNE

from phdnet.plots.base import FIGURES, FigureSpec, read_predictions
from phdnet.plots.style import OKABE_ITO, SINGLE_COLUMN, FigureError, Styles, legend_below, new_figure

# Colours here encode the manipulation, not the model; the same manipulation has the same colour in every panel.
_FIXED = {"Real": "#000000", "Deepfakes": OKABE_ITO[0], "Face2Face": OKABE_ITO[1], "FaceSwap": OKABE_ITO[2],
          "NeuralTextures": OKABE_ITO[3]}
_OTHERS = (OKABE_ITO[4], OKABE_ITO[5], OKABE_ITO[7])


@FIGURES.register("tsne")
class TsneFigure(FigureSpec):
    runs: dict[str, str]  # model -> prediction folder with embeddings
    max_points: int = Field(1500, ge=10)
    perplexity: float = Field(30.0, gt=0.0)
    seed: int = 42

    def _points(self, model: str, folder: str) -> tuple[np.ndarray, np.ndarray]:
        predictions = read_predictions(folder)
        if predictions.embedding is None:
            raise FigureError(f"{folder} holds no embeddings (predict with max_embeddings > 0)")
        n = len(predictions.embedding)
        if n < 10:
            raise FigureError(f"{model}: {n} embeddings are too few for t-SNE")
        keep = np.unique(np.linspace(0, n - 1, min(n, self.max_points)).round().astype(np.int64))
        rows = predictions.embedding_index[keep]
        names = np.where(predictions.label[rows] == 0, "Real", predictions.manipulation[rows])
        solver = TSNE(n_components=2, perplexity=min(self.perplexity, (keep.size - 1) / 3), init="pca",
                      random_state=self.seed)
        return solver.fit_transform(predictions.embedding[keep].astype(np.float64)), names

    def draw(self, styles: Styles) -> Figure:
        points = {model: self._points(model, folder) for model, folder in self.runs.items()}
        found = {str(n) for _, names in points.values() for n in names}
        order = [n for n in _FIXED if n in found] + sorted(found - set(_FIXED))
        others = [n for n in order if n not in _FIXED]
        if len(others) > len(_OTHERS):
            raise FigureError(f"too many manipulations to tell apart by colour: {order}")
        colors = {**_FIXED, **dict(zip(others, _OTHERS))}
        columns = min(2, len(points))
        rows = math.ceil(len(points) / columns)
        side = SINGLE_COLUMN / columns
        figure = new_figure(SINGLE_COLUMN, side * rows + 0.6)
        grid = figure.subplots(rows, columns, squeeze=False).ravel()
        for axes, (model, (xy, names)) in zip(grid, points.items()):
            styles.of(model)  # the model must be one of the config's
            for name in order:
                chosen = names == name
                axes.scatter(*xy[chosen].T, s=5, color=colors[name], alpha=0.7, linewidths=0)
            axes.set_title(model)
            axes.set_xticks([])
            axes.set_yticks([])
            axes.grid(False)
        for axes in grid[len(points) :]:
            axes.axis("off")
        handles = [Line2D([], [], color=colors[n], marker="o", linestyle="none") for n in order]
        legend_below(figure, handles, order, 3)
        return figure
