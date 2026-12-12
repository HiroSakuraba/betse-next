/**
 * Unified betse_next Live WebSocket Bridge Client (Binary Float32Array + JSON).
 * Shared across 2D, 3D, Morphogenesis, and Neuro-Glial HTML viewers.
 */
(function (global) {
  function decodeBinaryFrame(buf) {
    const dv = new DataView(buf);
    if (buf.byteLength < 16) return null;
    const magic =
      String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
    if (magic !== "BTNX") return null;
    const nCells = dv.getUint32(4, true);
    const t = dv.getFloat32(8, true);
    const flags = dv.getUint32(12, true);
    const paused = (flags & 1) !== 0;
    const vmem_mV = new Float32Array(buf, 16, nCells);
    const ko_mM = new Float32Array(buf, 16 + 4 * nCells, nCells);
    let sum = 0;
    for (let i = 0; i < nCells; i++) sum += vmem_mV[i];
    return {
      type: "frame",
      binary: true,
      t,
      paused,
      vmem_mV,
      ko_mM,
      mean_vmem_mV: nCells > 0 ? sum / nCells : 0,
    };
  }

  class BetseBridgeClient {
    constructor(url = "ws://127.0.0.1:8765", handlers = {}) {
      this.url = url;
      this.handlers = handlers;
      this.ws = null;
    }
    connect(url) {
      if (url) this.url = url;
      if (this.ws) this.ws.close();
      const ws = new WebSocket(this.url);
      ws.binaryType = "arraybuffer";
      ws.onopen = () => this.handlers.onOpen && this.handlers.onOpen(this.url);
      ws.onclose = () => this.handlers.onClose && this.handlers.onClose();
      ws.onerror = (e) => this.handlers.onError && this.handlers.onError(e);
      ws.onmessage = (ev) => {
        if (ev.data instanceof ArrayBuffer) {
          const frame = decodeBinaryFrame(ev.data);
          if (frame && this.handlers.onFrame) this.handlers.onFrame(frame);
        } else {
          const msg = JSON.parse(ev.data);
          if (msg.type === "geometry" && this.handlers.onGeometry) this.handlers.onGeometry(msg);
          else if (msg.type === "frame" && this.handlers.onFrame) this.handlers.onFrame(msg);
        }
      };
      this.ws = ws;
      return ws;
    }
    send(obj) {
      if (this.ws && this.ws.readyState === WebSocket.OPEN) {
        this.ws.send(JSON.stringify(obj));
      }
    }
    close() {
      if (this.ws) this.ws.close();
    }
  }

  global.BetseBridgeClient = BetseBridgeClient;
  global.decodeBetseBinaryFrame = decodeBinaryFrame;
})(window);
