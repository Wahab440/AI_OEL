from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

import joblib
import matplotlib
matplotlib.use("TkAgg")
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from .preprocessing import CLUSTER_FEATURES, CROP_FEATURES, YIELD_FEATURES
from .utils import load_csv, load_json, project_root

ROOT = project_root()
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"


def load_models() -> dict:
    models = {}
    models["classifier"] = joblib.load(MODELS_DIR / "decision_tree.joblib")
    models["clusterer"] = joblib.load(MODELS_DIR / "knn_cluster_assigner.joblib")
    models["regressor"] = joblib.load(MODELS_DIR / "linear_regression.joblib")
    return models


def build_feature_importance_figure() -> Figure:
    df = load_csv(RESULTS_DIR / "feature_importance.csv")
    fig = Figure(figsize=(4.5, 3.5), dpi=100)
    ax = fig.add_subplot(111)
    ax.barh(df["feature"], df["importance"], color="#4C78A8")
    ax.set_xlabel("Importance")
    ax.set_title("Feature Importance")
    fig.tight_layout()
    return fig


def build_cluster_scatter_figure() -> Figure:
    df = load_csv(RESULTS_DIR / "cluster_scatter.csv")
    fig = Figure(figsize=(4.5, 3.5), dpi=100)
    ax = fig.add_subplot(111)
    scatter = ax.scatter(df["pca1"], df["pca2"], c=df["cluster"], cmap="tab10", s=16)
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.set_title("Soil Clusters")
    fig.colorbar(scatter, ax=ax, label="Cluster")
    fig.tight_layout()
    return fig


def build_residual_figure() -> Figure:
    df = load_csv(RESULTS_DIR / "residuals.csv")
    fig = Figure(figsize=(4.5, 3.5), dpi=100)
    ax = fig.add_subplot(111)
    ax.scatter(df["y_pred"], df["residual"], color="#F58518", s=16)
    ax.axhline(0.0, color="#333333", linestyle="--", linewidth=1)
    ax.set_xlabel("Predicted Yield")
    ax.set_ylabel("Residual")
    ax.set_title("Residuals")
    fig.tight_layout()
    return fig


class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Smart Agriculture Decision Support")
        self.geometry("1200x800")

        self.models = {}
        self.metrics = {}
        self.cluster_guidance = [
            "Zone 0: monitor soil nutrients weekly.",
            "Zone 1: adjust irrigation scheduling.",
            "Zone 2: prioritize organic matter management.",
            "Zone 3: manage soil pH stabilization.",
        ]

        self._load_artifacts()
        self._build_layout()

    def _load_artifacts(self) -> None:
        try:
            self.models = load_models()
        except FileNotFoundError:
            messagebox.showerror(
                "Missing Artifacts",
                "Models are missing. Run: python -m src.models",
            )
            return

        try:
            self.metrics = load_json(RESULTS_DIR / "metrics.json")
        except FileNotFoundError:
            self.metrics = {}

    def _build_layout(self) -> None:
        main = ttk.Frame(self, padding=10)
        main.grid(row=0, column=0, sticky="nsew")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        input_frame = ttk.LabelFrame(main, text="Inputs", padding=10)
        input_frame.grid(row=0, column=0, sticky="nw")

        output_frame = ttk.LabelFrame(main, text="Outputs", padding=10)
        output_frame.grid(row=0, column=1, sticky="ne")

        plots_frame = ttk.LabelFrame(main, text="Visualizations", padding=10)
        plots_frame.grid(row=1, column=0, columnspan=2, sticky="nsew")
        main.rowconfigure(1, weight=1)
        plots_frame.columnconfigure((0, 1, 2), weight=1)

        self.input_vars = {}
        self._build_inputs(input_frame)
        self._build_outputs(output_frame)
        self._build_plots(plots_frame)

    def _build_inputs(self, parent: ttk.LabelFrame) -> None:
        crop_section = ttk.LabelFrame(parent, text="Crop Recommendation")
        crop_section.grid(row=0, column=0, sticky="w", padx=4, pady=4)

        for idx, feature in enumerate(CROP_FEATURES):
            var = tk.StringVar(value="0")
            self.input_vars[feature] = var
            ttk.Label(crop_section, text=feature).grid(row=idx, column=0, sticky="w")
            ttk.Entry(crop_section, textvariable=var, width=10).grid(
                row=idx, column=1, sticky="w"
            )

        yield_section = ttk.LabelFrame(parent, text="Yield Prediction")
        yield_section.grid(row=0, column=1, sticky="w", padx=12, pady=4)

        for idx, feature in enumerate(YIELD_FEATURES):
            var = tk.StringVar(value="0")
            self.input_vars[feature] = var
            ttk.Label(yield_section, text=feature).grid(row=idx, column=0, sticky="w")
            ttk.Entry(yield_section, textvariable=var, width=10).grid(
                row=idx, column=1, sticky="w"
            )

        ttk.Button(parent, text="Run Inference", command=self._run_inference).grid(
            row=1, column=0, columnspan=2, pady=8
        )

    def _build_outputs(self, parent: ttk.LabelFrame) -> None:
        self.output_text = tk.Text(parent, width=48, height=10, wrap="word")
        self.output_text.grid(row=0, column=0, sticky="nsew")
        self.output_text.insert("end", "Run inference to view outputs.\n")
        self.output_text.configure(state="disabled")

    def _build_plots(self, parent: ttk.LabelFrame) -> None:
        self._try_embed_plot(parent, 0, build_feature_importance_figure, "Feature Importance")
        self._try_embed_plot(parent, 1, build_cluster_scatter_figure, "Cluster Scatter")
        self._try_embed_plot(parent, 2, build_residual_figure, "Residuals")

    def _try_embed_plot(self, parent: ttk.LabelFrame, column: int, builder, title: str) -> None:
        frame = ttk.Frame(parent)
        frame.grid(row=0, column=column, sticky="nsew", padx=4, pady=4)
        try:
            fig = builder()
            canvas = FigureCanvasTkAgg(fig, master=frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)
        except FileNotFoundError:
            ttk.Label(frame, text=f"Missing plot data: {title}").pack()

    def _run_inference(self) -> None:
        if not self.models:
            messagebox.showerror(
                "Models Not Loaded",
                "Train the models first using: python -m src.models",
            )
            return

        try:
            crop_values = {feature: float(self.input_vars[feature].get()) for feature in CROP_FEATURES}
            yield_values = {feature: float(self.input_vars[feature].get()) for feature in YIELD_FEATURES}
        except ValueError:
            messagebox.showerror("Invalid Input", "All inputs must be numeric.")
            return

        crop_df = pd.DataFrame([crop_values])
        cluster_df = crop_df[CLUSTER_FEATURES]
        yield_df = pd.DataFrame([yield_values])

        crop_pred = self.models["classifier"].predict(crop_df)[0]
        cluster_pred = int(self.models["clusterer"].predict(cluster_df)[0])
        yield_pred = float(self.models["regressor"].predict(yield_df)[0])

        rmse = None
        if self.metrics:
            rmse = self.metrics.get("regression", {}).get("rmse")

        guidance = (
            self.cluster_guidance[cluster_pred]
            if cluster_pred < len(self.cluster_guidance)
            else f"Zone {cluster_pred}: apply site-specific management."
        )

        if rmse is not None:
            margin = 1.96 * float(rmse)
            lower = yield_pred - margin
            upper = yield_pred + margin
            yield_text = f"Predicted yield: {yield_pred:.2f} (95% band: {lower:.2f} to {upper:.2f})"
        else:
            yield_text = f"Predicted yield: {yield_pred:.2f}"

        output_lines = [
            f"Recommended crop: {crop_pred}",
            f"Soil cluster: {cluster_pred}",
            guidance,
            yield_text,
        ]

        self.output_text.configure(state="normal")
        self.output_text.delete("1.0", "end")
        self.output_text.insert("end", "\n".join(output_lines))
        self.output_text.configure(state="disabled")


if __name__ == "__main__":
    app = App()
    app.mainloop()
