#!/usr/bin/env python3
import csv
from delivery_agent import load_map_file, bfs, ucs, astar, simulate_delivery
import time

MAPS = [
    ("maps/map_small.txt", (0,0), (6,6)),
    ("maps/map_medium.txt", (0,0), (11,11)),
    ("maps/map_large.txt", (0,0), (24,19)),
    ("maps/map_dynamic.txt", (0,0), (8,8)),
]

ALGS = ["bfs", "ucs", "astar"]

def run_one(mapfile, start, goal, algo, simulate_dynamic=False):
    G = load_map_file(mapfile)
    start_time = time.time()
    res = simulate_delivery(G, start, goal, algorithm=algo, simulate_dynamic=simulate_dynamic, log_fn=lambda *a, **k: None)
    elapsed = time.time() - start_time
    return {
        "map": mapfile,
        "algo": algo,
        "success": res.get("success", False),
        "cost": res.get("cost", None),
        "nodes_expanded": res.get("nodes_expanded", None),
        "time": round(elapsed, 4)
    }

def main():
    rows = []
    for mapfile, start, goal in MAPS:
        for algo in ALGS:
            sim_dyn = (mapfile.endswith("map_dynamic.txt"))
            r = run_one(mapfile, start, goal, algo, simulate_dynamic=sim_dyn)
            rows.append(r)
            print(r)
    with open("experiment_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["map","algo","success","cost","nodes_expanded","time"])
        writer.writeheader()
        writer.writerows(rows)
    print("Wrote experiment_results.csv")

if __name__ == "__main__":
    main()
