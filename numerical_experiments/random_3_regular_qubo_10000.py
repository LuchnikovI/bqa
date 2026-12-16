import logging
from utils import run_benchmarks

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

config = {
    "description" : "This is a QUBO problem with 10,000 on a 3-regular graph with couplings and local fields sampled from uniform(-1, 1).",
    "experiment_name" : "random_3_regular_qubo_10000",
    "generator_function_name" : "generate_qubo_on_random_regular_graph",
    "args" : {
        "nodes_number" : 10000,
    },
    "max_bond_dim" : 4,
    "bp_eps" : 1e-6,
    "pinv_eps" : 1e-6,
    "measurement_threshold" : 0.95,
    "backend" : "cupy",
    "schedule" : {
        "total_time" : 2000.,
        "starting_mixing" : 1.,
        "actions" : [
            {
                "weight" : 1.,
                "steps_number" : 10000,
                "final_mixing" : 0.0,
            },
            "get_bloch_vectors",
        ]
    },
    "runtime_limit" : 100,  # MQLib heuristics runtime limit
    "hard_runtime_limit" : 7 * 24 * 3600,  # no effective wall-clock limit (mqlib_wrap default), as in the runs of the paper
    "seed" : [i + 42 for i in range(10)]
}

run_benchmarks(config)

