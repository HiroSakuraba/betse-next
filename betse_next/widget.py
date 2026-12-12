"""Jupyter `anywidget` and rich `_repr_html_()` wrappers for betse-next viewers.

Works out-of-the-box in JupyterLab, VS Code Notebooks, and Colab via `_repr_html_()`
with zero extra dependencies, and upgrades cleanly to a live `anywidget.AnyWidget`
when `pip install 'betse-next[jupyter]'` is installed.
"""

from __future__ import annotations

import html
from pathlib import Path
import tempfile

from betse_next.wound_replay import WoundExperiment, write_wound_replay


_IFRAME_WIDGET_ESM = """
export function render({ model, el }) {
  const frame = document.createElement("iframe");
  frame.style.width = "100%";
  frame.style.height = `${model.get("height")}px`;
  frame.style.border = "1px solid #263354";
  frame.style.borderRadius = "10px";
  frame.setAttribute("sandbox", "allow-scripts allow-downloads allow-same-origin");
  const update = () => {
    frame.srcdoc = model.get("html_src") || "";
    frame.style.height = `${model.get("height")}px`;
  };
  update();
  model.on("change:html_src", update);
  model.on("change:height", update);
  el.appendChild(frame);
}
export default { render };
"""


def _build_anywidget_instance(html_src: str, height: int):
    try:
        import anywidget
        import traitlets
    except ImportError as exc:
        raise ImportError(
            "anywidget is not installed. Install with: pip install 'betse-next[jupyter]' "
            "or display the widget directly in Jupyter using its built-in _repr_html_()."
        ) from exc

    class _BetseAnyWidget(anywidget.AnyWidget):
        _esm = _IFRAME_WIDGET_ESM
        html_src = traitlets.Unicode("").tag(sync=True)
        height = traitlets.Int(720).tag(sync=True)

    return _BetseAnyWidget(html_src=html_src, height=int(height))


class WoundReplayWidget:
    """Drop-in Jupyter notebook wrapper for `betse-next` offline wound replays."""

    _esm = _IFRAME_WIDGET_ESM

    def __init__(
        self,
        html_src: str | None = None,
        *,
        experiment: WoundExperiment | None = None,
        seed: int = 11,
        epochs: int = 6,
        height: int = 720,
    ) -> None:
        self.height = int(height)
        if html_src is not None:
            self.html_src = str(html_src)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                out_p = Path(tmp) / "replay.html"
                write_wound_replay(out_p, seed=seed, epochs=epochs, experiment=experiment)
                self.html_src = out_p.read_text(encoding="utf-8")

    @classmethod
    def from_html_file(cls, path: str | Path, *, height: int = 720) -> "WoundReplayWidget":
        return cls(html_src=Path(path).read_text(encoding="utf-8"), height=height)

    def _repr_html_(self) -> str:
        escaped = html.escape(self.html_src, quote=True)
        return (
            f'<iframe srcdoc="{escaped}" '
            f'style="width:100%;height:{self.height}px;border:1px solid #263354;border-radius:10px;" '
            f'sandbox="allow-scripts allow-downloads"></iframe>'
        )

    def to_anywidget(self):
        """Return a live `anywidget.AnyWidget` instance if `anywidget` is installed."""
        return _build_anywidget_instance(self.html_src, self.height)


class LiveBridgeWidget:
    """Drop-in Jupyter notebook wrapper for the binary `Float32Array` live WebSocket viewer."""

    _esm = _IFRAME_WIDGET_ESM

    def __init__(
        self,
        ws_url: str = "ws://127.0.0.1:8765",
        *,
        binary: bool = True,
        height: int = 640,
    ) -> None:
        self.ws_url = str(ws_url)
        self.binary = bool(binary)
        self.height = int(height)
        self.html_src = self._load_viewer_html()

    def _load_viewer_html(self) -> str:
        repo_root = Path(__file__).resolve().parents[1]
        viewer_path = repo_root / "viewers" / "betse_next_live_bridge.html"
        if viewer_path.exists():
            src = viewer_path.read_text(encoding="utf-8")
            src = src.replace("ws://127.0.0.1:8765", self.ws_url)
            return src
        mode = "binary Float32Array" if self.binary else "JSON"
        return (
            f"<!doctype html><html><body style='background:#0b1020;color:#e5ecff;font-family:sans-serif;padding:16px'>"
            f"<h3>betse-next Live Bridge ({html.escape(mode)})</h3>"
            f"<p>Connect to <code>{html.escape(self.ws_url)}</code></p></body></html>"
        )

    def _repr_html_(self) -> str:
        escaped = html.escape(self.html_src, quote=True)
        return (
            f'<iframe srcdoc="{escaped}" '
            f'style="width:100%;height:{self.height}px;border:1px solid #263354;border-radius:10px;" '
            f'sandbox="allow-scripts allow-same-origin"></iframe>'
        )

    def to_anywidget(self):
        """Return a live `anywidget.AnyWidget` instance if `anywidget` is installed."""
        return _build_anywidget_instance(self.html_src, self.height)
