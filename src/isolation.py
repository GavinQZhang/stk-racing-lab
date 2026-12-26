"""Fresh simulation state per race. A reset alone can retain engine history."""

import multiprocessing as mp


def isolated(worker, jobs, workers):
    ctx = mp.get_context("forkserver")
    ctx.set_forkserver_preload(["src.prime"])
    with ctx.Pool(workers, maxtasksperchild=1) as pool:
        yield from pool.imap(worker, jobs, chunksize=1)
