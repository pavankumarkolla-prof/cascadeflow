"""Per-node ARIMA forecasting — Phase 1 of Algorithm 1.

Given an observed state history over a rolling window W, fit an ARIMA(p,d,q)
model to the utilization and queue-depth series for each node, and produce
k-step-ahead forecasts u_hat(t+k), q_hat(t+k).

If statsmodels is not installed, falls back to a deterministic
exponentially-weighted-moving-average forecaster so the rest of the pipeline
remains runnable in minimal environments.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

from cascadeflow.state import NodeState


@dataclass
class NodeForecast:
    node: str
    u_hat: float
    q_hat: float
    horizon_steps: int


class NodeForecaster:
    """ARIMA-based k-step forecaster for utilization and queue depth.

    Usage:
        fc = NodeForecaster(order=(1, 0, 1))
        forecast = fc.forecast("gpu_a", history, k=5)
    """

    def __init__(self, order: tuple[int, int, int] = (1, 0, 1)) -> None:
        self.order = order
        self._have_statsmodels = self._check_statsmodels()

    @staticmethod
    def _check_statsmodels() -> bool:
        try:
            import statsmodels.api  # noqa: F401
            return True
        except ImportError:
            return False

    def forecast(
        self,
        node: str,
        history: list[NodeState],
        k: int = 1,
    ) -> NodeForecast:
        """k-step-ahead forecast for a single node's (u, q) time series."""
        if k < 1:
            raise ValueError(f"horizon k must be >= 1, got {k}")
        if len(history) < 3:
            # Too short for any meaningful fit; carry-forward last observation.
            last = history[-1] if history else NodeState(u=0.0, q=0.0)
            return NodeForecast(node=node, u_hat=last.u, q_hat=last.q, horizon_steps=k)

        u_series = [s.u for s in history]
        q_series = [s.q for s in history]

        if self._have_statsmodels:
            u_hat = self._arima_forecast(u_series, k)
            q_hat = self._arima_forecast(q_series, k)
        else:
            u_hat = self._ewma_forecast(u_series, k)
            q_hat = self._ewma_forecast(q_series, k)

        # Clamp to physically-valid ranges.
        u_hat = max(0.0, min(1.0, u_hat))
        q_hat = max(0.0, q_hat)
        return NodeForecast(node=node, u_hat=u_hat, q_hat=q_hat, horizon_steps=k)

    def forecast_all(
        self,
        histories: dict[str, list[NodeState]],
        k: int = 1,
    ) -> dict[str, NodeForecast]:
        return {node: self.forecast(node, h, k=k) for node, h in histories.items()}

    def _arima_forecast(self, series: list[float], k: int) -> float:
        from statsmodels.tsa.arima.model import ARIMA

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = ARIMA(series, order=self.order).fit()
                forecast = model.forecast(steps=k)
                return float(forecast[-1])
            except Exception:
                return self._ewma_forecast(series, k)

    @staticmethod
    def _ewma_forecast(series: list[float], k: int, alpha: float = 0.4) -> float:
        """Exponentially-weighted moving average, projected k steps ahead.

        Used as a deterministic fallback when statsmodels is unavailable.
        Extrapolates the local trend linearly across the forecast horizon.
        """
        if not series:
            return 0.0
        level = series[0]
        for x in series[1:]:
            level = alpha * x + (1 - alpha) * level
        if len(series) >= 2:
            trend = series[-1] - series[-2]
            return level + trend * k
        return level
