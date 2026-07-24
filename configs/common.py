import os

import pandas as pd


def should_load_v_single():
    return os.environ.get(
        "PARAM_LOAD_V_SINGLE",
        os.environ.get("PARAM_2POOL_LOAD_V_SINGLE", "1"),
    ) != "0"


def build_state_space(namespace):
    num_epoch = namespace["num_epoch"]
    num_pool = namespace["num_pool"]
    N = namespace["N"]
    Qmax = namespace["Qmax"]

    if num_epoch > 1:
        Y_range = []
        for pool in range(num_pool):
            Y_range.append([X + 1 if X < N[pool] else N[pool] + 1 for X in range(N[pool] + Qmax[pool] + 1)])
        X_initial_idx = []
        for pool in range(num_pool):
            X_initial_idx.append([sum(Y_range[pool][:i]) for i in range(len(Y_range[pool]))])
    else:
        Y_range = []
        for pool in range(num_pool):
            Y_range.append([1 for X in range(N[pool] + Qmax[pool] + 1)])
        X_initial_idx = []
        for pool in range(num_pool):
            X_initial_idx.append([sum(Y_range[pool][:i]) for i in range(len(Y_range[pool]))])

    dims = [int(sum(Y_range[pool])) for pool in range(num_pool)]
    data = []
    for X in range((Qmax[0] * num_pool + N.sum() + 1)):
        for epoch in range(num_epoch):
            data.append([X, epoch])
    V_single_store = pd.DataFrame(data)
    V_single_store.columns = ["X_single", "epoch"]

    namespace["Y_range"] = Y_range
    namespace["X_initial_idx"] = X_initial_idx
    namespace["dims"] = dims
    namespace["V_single_store"] = V_single_store


def attach_v_single(namespace, candidates):
    if not should_load_v_single():
        namespace["V_single"] = None
        namespace["V_single_store"]["V_single"] = 0.0
        return

    for candidate in candidates:
        if os.path.exists(candidate):
            namespace["V_single"] = namespace["np"].load(candidate)
            namespace["V_single_store"]["V_single"] = namespace["V_single"]
            return

    raise FileNotFoundError(
        "V_single file not found. Run `python run_pipeline.py --pool_config "
        + str(namespace["num_pool"])
        + " --compute_only` first. Checked: "
        + ", ".join(candidates)
    )
