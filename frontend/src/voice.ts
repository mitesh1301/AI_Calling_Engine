// Browser side of a voice call: microphone -> server, server audio -> speakers.
// Protocol: see backend/app/api/sessions.py (voice WebSocket).
import type { VoiceEvent } from "./types";

export type VoiceStatus =
  | "connecting"
  | "loading"
  | "listening"
  | "user_speaking"
  | "transcribing"
  | "thinking"
  | "agent_speaking"
  | "ended";

export interface VoiceHandlers {
  onEvent: (ev: VoiceEvent) => void;
  onStatus: (status: VoiceStatus) => void;
  onLevel?: (level: number) => void;
}

/** Plays agent audio chunks back to back; stops instantly on barge-in. */
class Player {
  private nextTime = 0;
  private sources = new Set<AudioBufferSourceNode>();
  private seq = 0;
  private minSeq = 0;
  private played = 0;

  constructor(
    private ctx: AudioContext,
    private onChange: () => void,
    private onDrained: (seq: number, chunks: number) => void,
  ) {}

  get playing(): boolean {
    return this.sources.size > 0;
  }

  play(seq: number, rate: number, pcm: Int16Array): void {
    if (seq < this.minSeq || seq < this.seq) return; // audio from a reply the caller interrupted
    if (seq > this.seq) {
      this.seq = seq;
      this.played = 0;
    }
    const buf = this.ctx.createBuffer(1, pcm.length, rate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < pcm.length; i++) data[i] = pcm[i] / 32768;
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.connect(this.ctx.destination);
    const start = Math.max(this.ctx.currentTime + 0.03, this.nextTime);
    src.start(start);
    this.nextTime = start + buf.duration;
    this.sources.add(src);
    src.onended = () => {
      this.sources.delete(src);
      if (seq === this.seq) {
        this.played += 1;
        if (this.sources.size === 0) this.onDrained(seq, this.played);
      }
      this.onChange();
    };
    this.onChange();
  }

  stop(): void {
    this.minSeq = this.seq + 1;
    for (const s of this.sources) {
      s.onended = null;
      try {
        s.stop();
      } catch {
        /* not started yet */
      }
    }
    this.sources.clear();
    this.nextTime = 0;
    this.onChange();
  }
}

export class VoiceClient {
  readonly ctx: AudioContext;
  private ws: WebSocket | null = null;
  private stream: MediaStream | null = null;
  private mic: AudioWorkletNode | null = null;
  private player: Player;
  private ready = false;
  private ended = false;
  private serverStatus: VoiceStatus = "connecting";
  private userSpeaking = false;
  private lastStatus: VoiceStatus | null = null;
  muted = false;

  /** Create from a click handler: browsers only allow audio to start after a user gesture. */
  constructor(private handlers: VoiceHandlers) {
    this.ctx = new AudioContext();
    void this.ctx.resume();
    this.player = new Player(
      this.ctx,
      () => this.emitStatus(),
      (seq, chunks) => this.sendJson({ type: "playback_done", seq, chunks }),
    );
  }

  /** Ask for the microphone. Rejects if the user blocks it. */
  async openMic(): Promise<void> {
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
    await this.ctx.audioWorklet.addModule("/mic-worklet.js");
    const source = this.ctx.createMediaStreamSource(this.stream);
    this.mic = new AudioWorkletNode(this.ctx, "mic-processor");
    this.mic.port.onmessage = (e: MessageEvent<{ pcm: ArrayBuffer; level: number }>) => {
      this.handlers.onLevel?.(this.muted ? 0 : e.data.level);
      if (this.ready && !this.muted && !this.ended && this.ws?.readyState === WebSocket.OPEN) {
        this.ws.send(e.data.pcm);
      }
    };
    // Keep the node pulled by the audio graph without making the microphone audible.
    const sink = this.ctx.createGain();
    sink.gain.value = 0;
    source.connect(this.mic).connect(sink).connect(this.ctx.destination);
  }

  connect(url: string): void {
    const ws = new WebSocket(url);
    ws.binaryType = "arraybuffer";
    ws.onmessage = (m) => {
      if (m.data instanceof ArrayBuffer) {
        const view = new DataView(m.data);
        const seq = view.getUint32(0, true);
        const rate = view.getUint32(4, true);
        this.player.play(seq, rate, new Int16Array(m.data, 8));
        return;
      }
      this.onJson(JSON.parse(m.data) as VoiceEvent);
    };
    ws.onclose = () => this.finish();
    this.ws = ws;
    this.emitStatus();
  }

  private onJson(ev: VoiceEvent): void {
    switch (ev.type) {
      case "status":
        this.serverStatus = ev.status as VoiceStatus;
        break;
      case "ready":
        this.ready = true;
        this.serverStatus = "listening";
        break;
      case "vad":
        this.userSpeaking = ev.speaking;
        break;
      case "interrupt":
        this.player.stop();
        break;
      case "turn_complete":
      case "agent_line":
        this.serverStatus = "listening";
        break;
      case "call_ended":
        this.ended = true;
        break;
    }
    this.handlers.onEvent(ev);
    this.emitStatus();
  }

  private emitStatus(): void {
    let s: VoiceStatus;
    if (this.ended) s = "ended";
    else if (this.player.playing) s = "agent_speaking";
    else if (this.userSpeaking) s = "user_speaking";
    else s = this.serverStatus;
    if (s !== this.lastStatus) {
      this.lastStatus = s;
      this.handlers.onStatus(s);
    }
  }

  private sendJson(msg: unknown): void {
    if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(msg));
  }

  sendText(text: string): void {
    this.sendJson({ type: "caller_text", text });
  }

  setMuted(muted: boolean): void {
    this.muted = muted;
  }

  hangup(): void {
    this.sendJson({ type: "hangup" });
  }

  private finish(): void {
    this.ended = true;
    this.emitStatus();
    this.close();
  }

  /** Release the microphone and audio device. Safe to call more than once. */
  close(): void {
    this.ready = false;
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.mic?.disconnect();
    this.mic = null;
    if (this.ws && this.ws.readyState <= WebSocket.OPEN) this.ws.close();
    if (this.ctx.state !== "closed") {
      // Let the goodbye finish playing before releasing the speakers.
      setTimeout(() => void this.ctx.close().catch(() => undefined), 3000);
    }
  }
}
