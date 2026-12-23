import threading, time, warnings
import numpy as np, soundcard as sc
warnings.simplefilter("ignore")
stop = False
def play(s):
    with s.player(samplerate=48000, channels=2, blocksize=2048) as p:
        n = 0
        while not stop:
            t = np.arange(n, n + 4800) / 48000
            p.play(np.repeat((0.3*np.sin(2*np.pi*700*t)).astype(np.float32)[:, None], 2, 1)); n += 4800
print("default", sc.default_speaker().id)
for s in sc.all_speakers():
    stop = False
    th = threading.Thread(target=play, args=(s,)); th.start(); time.sleep(1)
    l = sc.get_microphone(id=s.id, include_loopback=True)
    print(s, s.id, "->", l, l.id, l.isloopback, l.channels)
    for kw in ({}, {"channels": 1}, {"channels": 2}, {"blocksize": 1024}, {"blocksize": 9600}):
        try:
            with l.recorder(samplerate=48000, **kw) as r:
                x = np.concatenate([r.record(numframes=4800) for _ in range(10)])
            print(kw, x.shape, np.abs(x).max(0))
        except Exception as e:
            print(kw, repr(e))
    m = sc.default_microphone()
    with m.recorder(samplerate=48000, channels=1) as r:
        print("mic", np.abs(r.record(numframes=24000)).max())
    stop = True; th.join()
