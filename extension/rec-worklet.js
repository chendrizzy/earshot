// earshot recorder worklet for the offscreen document (tabcapture mode): 2048-frame planar stereo chunks.
const CHUNK = 2048;
registerProcessor('earshot-rec', class extends AudioWorkletProcessor {
  constructor() {
    super(); this.on = true; this.n = 0; this.f0 = 0;
    this.l = new Float32Array(CHUNK); this.r = new Float32Array(CHUNK);
    this.port.onmessage = () => { this.on = false; };
  }
  process(ins) {
    if (!this.on) return false;
    const c = ins[0], m = c && c.length ? c[0].length : 128;
    for (let k = 0; k < m; k++) {
      if (this.n === 0) this.f0 = currentFrame + k;
      this.l[this.n] = c && c.length ? c[0][k] : 0;
      this.r[this.n] = c && c.length ? (c[1] || c[0])[k] : 0;
      if (++this.n === CHUNK) {
        this.port.postMessage({ f0: this.f0, l: this.l, r: this.r }, [this.l.buffer, this.r.buffer]);
        this.l = new Float32Array(CHUNK); this.r = new Float32Array(CHUNK); this.n = 0;
      }
    }
    return true;
  }
});
