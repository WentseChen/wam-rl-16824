"""Is an episode the same in a reused simulator process as in a fresh one? Run seed B fresh, then seed A followed by seed B
in one process, with the same actions, and compare every state and image of seed B; also time both resets."""
import os, sys, time, multiprocessing as mp
import numpy as np

TASK, LIM, SB, NCH = sys.argv[1], int(sys.argv[2]), int(sys.argv[4]), int(sys.argv[5])
SA = [int(x) for x in sys.argv[3].split(",")]  # episodes the reused process plays before seed B


def target(conn):
    from env_worker import worker
    worker(conn, 0, None, None, True, "seen", 0.01)


def episode(a, seed):
    t = time.time(); a.send(("reset", (TASK, LIM, seed, "seen"))); s, r = a.recv(); t_reset = time.time() - t
    st = r["obs"]["state"]; rng = np.random.RandomState(0); states, imgs = [st], [r["obs"]["image"]]
    instr = r["obs"]["instruction"]
    for c in range(NCH):
        act = np.tile(st, (16, 1)) + np.cumsum(rng.normal(0, 0.01, (16, 14)), 0)
        a.send(("step", act)); s, r = a.recv()
        if r["done"]: break
        st = r["obs"]["state"]; states.append(st); imgs.append(r["obs"]["image"])
    return np.array(states), np.array(imgs), instr, t_reset


def run(seeds):
    ctx = mp.get_context("spawn"); a, b = ctx.Pipe()
    t = time.time(); p = ctx.Process(target=target, args=(b,)); p.start(); a.recv(); print("process start-up %.1f s" % (time.time() - t), flush=True)
    out = [episode(a, s) for s in seeds]
    a.send(("close", None)); p.join(60)
    return out


if __name__ == "__main__":
    fresh = run([SB])[0]
    reused = run(SA + [SB])
    s0, i0, n0, r0 = fresh; s1, i1, n1, r1 = reused[-1]
    n = min(len(s0), len(s1))
    print("chunks", len(s0), len(s1), "instruction equal", n0 == n1)
    print("state identical", np.array_equal(s0[:n], s1[:n]), "max abs diff", float(np.abs(s0[:n] - s1[:n]).max()))
    print("image identical", np.array_equal(i0[:n], i1[:n]), "max abs diff", float(np.abs(i0[:n].astype(float) - i1[:n]).max()))
    print("reset s: in a fresh process %.1f | in a reused process %.1f" % (r0, r1))
