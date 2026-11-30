import cProfile, pstats, io, os, sys, time, multiprocessing as mp
import numpy as np
TASK, LIM, SEED, NCH = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
def target(conn):
    from env_worker import worker
    pr = cProfile.Profile(); pr.enable()
    try: worker(conn, 0, None, None, True, 'seen', 0.01)
    finally:
        pr.disable(); pr.dump_stats(os.environ['PROF_OUT'])
if __name__ == '__main__':
    ctx = mp.get_context('spawn'); a, b = ctx.Pipe()
    p = ctx.Process(target=target, args=(b,)); p.start(); print(a.recv()[0], flush=True)
    t = time.time(); a.send(('reset', (TASK, LIM, SEED, 'seen'))); s, r = a.recv(); print('reset', s, round(time.time() - t, 2), flush=True)
    st = r['obs']['state']; rng = np.random.RandomState(0); ts = []
    for c in range(NCH):
        act = np.tile(st, (16, 1)) + np.cumsum(rng.normal(0, 0.01, (16, 14)), 0)
        t = time.time(); a.send(('step', act)); s, r = a.recv(); ts.append((time.time() - t, r.get('t_render', 0)))
        if s != 'ok' or r['done']: print('done', s, c); break
        st = r['obs']['state']
    ts = np.array(ts); print('chunks', len(ts), 'mean step s', ts[:, 0].mean().round(3), 'of which obs/pack s', ts[:, 1].mean().round(3), flush=True)
    a.send(('close', None)); p.join(60)
    s = io.StringIO(); ps = pstats.Stats(os.environ['PROF_OUT'], stream=s); ps.sort_stats('cumulative').print_stats(45); ps.sort_stats('tottime').print_stats(30); print(s.getvalue()[:14000])
