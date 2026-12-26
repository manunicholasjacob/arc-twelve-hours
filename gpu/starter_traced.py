"""Launcher: fills the task queue and forks one worker per GPU.

The queue *ordering* is a config knob here, because it is one of the things
under study. NVARC uses JSON key order, which is arbitrary; a hard global
deadline turns arbitrary order into an arbitrary choice of which tasks get zero
compute.
"""
import os
import time
import json
import argparse
import torch.multiprocessing as mp


def local_worker(rank, queue, end_time):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)
    import torch
    torch.set_default_device("cpu")

    # Unsloth patches the process on import; staggering avoids a race between ranks.
    if rank > 0:
        while not os.path.exists(f"/kaggle/worker{rank-1}"):
            time.sleep(5)

    from arc_solver_traced import worker

    with open(f"/kaggle/worker{rank}", "w") as f:
        f.write("Ok")
    print(f"[Rank {rank}] start!", flush=True)
    worker(rank, queue, end_time)
    print(f"[Rank {rank}] done!", flush=True)


def order_keys(keys, mode, ch):
    if mode == "given":
        return keys
    if mode == "shuffle":
        import random
        r = random.Random(0)
        k = list(keys)
        r.shuffle(k)
        return k
    if mode == "small_first":
        # cheapest-looking first, by total demonstration area. A pure
        # scheduling change: no task is treated differently, only sooner.
        def area(k):
            t = ch[k]
            return sum(len(p["input"]) * len(p["input"][0]) +
                       len(p["output"]) * len(p["output"][0]) for p in t["train"])
        return sorted(keys, key=area)
    raise ValueError(mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--end-time", type=float, default=0.0)
    parser.add_argument("--order", default=os.getenv("ARCB_ORDER", "given"))
    parser.add_argument("--limit", type=int, default=int(os.getenv("ARCB_LIMIT", "0")))
    parser.add_argument("--gpus", type=int, default=int(os.getenv("ARCB_GPUS", "0")))
    args = parser.parse_args()

    if args.gpus <= 0:
        # Don't hard-code 4: a fallback to a two-GPU shape would otherwise crash
        # in mp.spawn rather than just running slower.
        import torch
        args.gpus = max(1, torch.cuda.device_count())

    rerun_mode = os.getenv("KAGGLE_IS_COMPETITION_RERUN")
    from arc_paths import find_data, describe_inputs
    print(describe_inputs(), flush=True)
    base = find_data()
    test_path = os.path.join(
        base, "arc-agi_test_challenges.json" if rerun_mode else "arc-agi_evaluation_challenges.json")

    with open(test_path) as f:
        data = json.load(f)

    keys = order_keys(list(data.keys()), args.order, data)
    # The limit applies to the commit run only. Kaggle scores a submission by
    # re-executing this notebook against the hidden test set, and that execution
    # must cover every task — a limit leaking into it would silently truncate the
    # submission. The commit run is only a rehearsal plus a measurement, so
    # shortening it saves GPU quota without touching the score.
    if args.limit and not rerun_mode:
        keys = keys[: args.limit]
        print(f"commit run limited to {args.limit} tasks; the scored rerun is not limited",
              flush=True)
    print(f"queueing {len(keys)} tasks, order={args.order}, gpus={args.gpus}", flush=True)

    os.makedirs("/kaggle/working/trace", exist_ok=True)
    with open("/kaggle/working/trace/queue_order.json", "w") as f:
        json.dump({"order": args.order, "keys": keys}, f)

    # Multi-pass, enqueued pass-major: every task gets its first pass before any
    # task gets a second. If the deadline lands mid-pass-2 the run degrades by
    # losing second passes, never by starving a task of its first — which is the
    # failure mode a single generous pass has. A later pass re-runs test-time
    # training under a different augmentation seed, so its candidates are
    # decorrelated from the first pass's; the decoder pools them by task id and
    # votes over the union.
    passes = max(1, int(os.getenv("ARCB_PASSES", "1")))
    queue = mp.Manager().Queue()
    for p in range(passes):
        for k in keys:
            queue.put(k if p == 0 else f"{k}#p{p}")
    for _ in range(args.gpus):        # one poison pill per worker
        queue.put(None)
    print(f"queued {len(keys)} tasks x {passes} pass(es)", flush=True)

    mp.spawn(local_worker, args=(queue, args.end_time), nprocs=args.gpus, join=True)
