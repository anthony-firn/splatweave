// A worker of the threaded check (threads.js). Every worker instantiates the same module on the shared memory, with
// a small WASI shim (preview 1: what Rust's std uses here) and wasi-threads' thread-spawn.
//   pool:   waits on its mailbox slot; a spawn posted there runs as wasi_thread_start(tid, arg) (a rayon thread)
//   driver: initialises the module, makes the pool (cam_threads), streams the frames in and solves (stream.js);
//           with gpu, it makes the features on WebGPU (gpusift.js)
// Mailbox (Int32 over a SharedArrayBuffer): [0] the last thread id, then per slot [state, tid, arg]; state 0 idle,
// 3 being written, 1 posted, 2 running.
import { stream } from "./stream.js";

const ENOSYS = 52, EBADF = 8, EAGAIN = 6;

function shim(memory, mailbox, slots) {
  const mb = new Int32Array(mailbox);
  const view = () => new DataView(memory.buffer);
  const u8 = (p, n) => new Uint8Array(memory.buffer, p, n);
  const now_ns = () => BigInt(Math.round((performance.timeOrigin + performance.now()) * 1e6));
  const sleeper = new Int32Array(new SharedArrayBuffer(4));
  const wasi = {
    args_sizes_get: (c, s) => (view().setUint32(c, 0, true), view().setUint32(s, 0, true), 0),
    args_get: () => 0,
    environ_sizes_get: (c, s) => (view().setUint32(c, 0, true), view().setUint32(s, 0, true), 0),
    environ_get: () => 0,
    clock_res_get: (_id, p) => (view().setBigUint64(p, 1000n, true), 0),
    clock_time_get: (_id, _precision, p) => (view().setBigUint64(p, now_ns(), true), 0),
    fd_write: (fd, iovs, n, written) => {
      const v = view();
      let text = "", total = 0;
      for (let k = 0; k < n; k++) {
        const p = v.getUint32(iovs + 8 * k, true), len = v.getUint32(iovs + 8 * k + 4, true);
        text += new TextDecoder().decode(u8(p, len).slice());
        total += len;
      }
      (fd === 2 ? console.error : console.log)(text);
      v.setUint32(written, total, true);
      return 0;
    },
    fd_prestat_get: () => EBADF,
    fd_prestat_dir_name: () => EBADF,
    fd_close: () => 0,
    fd_fdstat_get: () => EBADF,
    fd_seek: () => EBADF,
    random_get: (p, n) => {
      for (let o = 0; o < n; o += 65536) {
        const part = new Uint8Array(Math.min(65536, n - o));
        crypto.getRandomValues(part);
        u8(p + o, part.length).set(part);
      }
      return 0;
    },
    sched_yield: () => 0,
    poll_oneoff: (subs, events, n, count) => {
      // sleeps only (clock subscriptions): wait the longest timeout, report the first subscription
      const v = view();
      let ms = 0;
      for (let k = 0; k < n; k++) {
        if (v.getUint8(subs + 48 * k + 8) === 0) ms = Math.max(ms, Number(v.getBigUint64(subs + 48 * k + 24, true)) / 1e6);
      }
      Atomics.wait(sleeper, 0, 0, ms);
      v.setBigUint64(events, v.getBigUint64(subs, true), true);
      v.setUint16(events + 8, 0, true);
      v.setUint8(events + 10, 0);
      v.setUint32(count, 1, true);
      return 0;
    },
    proc_exit: (code) => {
      throw new Error(`the module exited (${code})`);
    },
  };
  const preview1 = new Proxy(wasi, { get: (t, k) => t[k] ?? (() => ENOSYS) });
  const spawn = (arg) => {
    for (let k = 0; k < slots; k++) {
      const b = 1 + 3 * k;
      if (Atomics.compareExchange(mb, b, 0, 3) === 0) {
        const tid = Atomics.add(mb, 0, 1) + 1;
        mb[b + 1] = tid;
        mb[b + 2] = arg;
        Atomics.store(mb, b, 1);
        Atomics.notify(mb, b);
        return tid;
      }
    }
    return -EAGAIN;
  };
  return { env: { memory }, wasi_snapshot_preview1: preview1, wasi: { "thread-spawn": spawn } };
}

self.onmessage = async (e) => {
  const { role, module, memory, mailbox, slots } = e.data;
  try {
    const { exports: w } = await WebAssembly.instantiate(module, shim(memory, mailbox, slots));
    if (role === "pool") {
      const mb = new Int32Array(mailbox), b = 1 + 3 * e.data.slot;
      for (;;) {
        Atomics.wait(mb, b, 0);
        if (Atomics.load(mb, b) !== 1) continue;
        Atomics.store(mb, b, 2);
        w.wasi_thread_start(mb[b + 1], mb[b + 2]);
        Atomics.store(mb, b, 0);
      }
    }
    w._initialize?.();
    const progress = (p) => self.postMessage({ progress: p });
    const answer = () => new TextDecoder().decode(new Uint8Array(memory.buffer, w.cam_out_ptr(), w.cam_out_len()).slice());
    if (w.cam_threads(e.data.threads) !== 0) throw new Error(`threads: ${answer()}`);
    // with gpu, the features on WebGPU from this worker (gpusift.js); with check, compared with the CPU's; with
    // timing, the GPU's passes timed; with save, the features sent to the server
    const gpu = e.data.gpu ? await (await import("./gpusift.js")).GpuSift.create({ timing: !!e.data.timing }) : null;
    self.postMessage({ report: await stream(w, memory, e.data.batch, progress, gpu, { compare: !!e.data.check, save: e.data.save }) });
  } catch (err) {
    self.postMessage({ error: `${role}: ${err.name}: ${err.message}` });
  }
};
