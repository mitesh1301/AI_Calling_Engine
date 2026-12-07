// Microphone capture for voice calls: downsample to 16 kHz mono 16-bit PCM in 20 ms chunks.
// Runs on the audio thread; posts { pcm: ArrayBuffer, level: number } to the main thread.
const TARGET_RATE = 16000;
const CHUNK = 320; // 20 ms at 16 kHz

class MicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / TARGET_RATE; // sampleRate is the AudioContext rate (44.1/48 kHz)
    this.pos = 0;
    this.acc = 0;
    this.n = 0;
    this.out = new Int16Array(CHUNK);
    this.idx = 0;
    this.sumSq = 0;
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      // Average the input samples that fall into each output sample (a simple low-pass filter).
      this.acc += ch[i];
      this.n += 1;
      this.pos += 1;
      if (this.pos >= this.ratio) {
        this.pos -= this.ratio;
        const v = Math.max(-1, Math.min(1, this.acc / this.n));
        this.acc = 0;
        this.n = 0;
        this.sumSq += v * v;
        this.out[this.idx++] = v < 0 ? v * 0x8000 : v * 0x7fff;
        if (this.idx === CHUNK) {
          const level = Math.sqrt(this.sumSq / CHUNK);
          this.port.postMessage({ pcm: this.out.buffer, level }, [this.out.buffer]);
          this.out = new Int16Array(CHUNK);
          this.idx = 0;
          this.sumSq = 0;
        }
      }
    }
    return true;
  }
}

registerProcessor("mic-processor", MicProcessor);
