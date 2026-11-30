"""Run the same seed and actions with WAM_FAST=0 and 1; compare every observed state and the timing."""
import os, sys, time, multiprocessing as mp
import numpy as np

TASK, LIM, SEED, NCH = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])


def target(conn, fast):
    os.environ["WAM_FAST"] = fast
    from env_worker import worker
    worker(conn, 0, None, None, True, "seen", 0.01)


def run(fast):
    ctx = mp.get_context("spawn"); a, b = ctx.Pipe()
    p = ctx.Process(target=target, args=(b, fast)); p.start(); a.recv()
    a.send(("reset", (TASK, LIM, SEED, "seen"))); s, r = a.recv()
    st = r["obs"]["state"]; rng = np.random.RandomState(0); states, imgs, ts = [st], [r["obs"]["image"]], []
    for c in range(NCH):
        act = np.tile(st, (16, 1)) + np.cumsum(rng.normal(0, 0.01, (16, 14)), 0)
        t = time.time(); a.send(("step", act)); s, r = a.recv(); ts.append(time.time() - t - r["t_render"])
        if r["done"]: break
        st = r["obs"]["state"]; states.append(st); imgs.append(r["obs"]["image"])
    a.send(("close", None)); p.join(60)
    return np.array(states), np.array(imgs), np.array(ts)


if __name__ == "__main__":
    s0, i0, t0 = run("0")
    s1, i1, t1 = run("1")
    n = min(len(s0), len(s1))
    print("chunks", len(s0), len(s1))
    print("state identical", np.array_equal(s0[:n], s1[:n]), "max abs diff", float(np.abs(s0[:n] - s1[:n]).max()))
    print("image identical", np.array_equal(i0[:n], i1[:n]), "max abs diff", float(np.abs(i0[:n] - i1[:n]).max()))
    print("physics s/chunk  original %.3f  fast %.3f  speedup %.2fx" % (t0.mean(), t1.mean(), t0.mean() / t1.mean()))
