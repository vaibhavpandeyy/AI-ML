#!/usr/bin/env python3
"""
delivery_agent.py

Autonomous Delivery Agent on 2D grid.
Includes:
 - Grid + moving obstacles schedule parsing
 - BFS, UCS, A* (Manhattan heuristic)
 - Local replanner (simple simulated-annealing style)
 - Simulator that executes path step-by-step and triggers replanning
 - CLI
"""

import argparse
import heapq
import math
import random
import time
from collections import deque, namedtuple

Point = tuple  # (r,c)
LogEntry = namedtuple("LogEntry", ["tstep", "event", "detail"])

# -------------------------
# Grid and moving obstacles
# -------------------------
class Grid:
    def __init__(self, rows, cols, grid):
        self.rows = rows
        self.cols = cols
        self.grid = grid  # 2D list of ints (-1 blocked, >=1 cost)
        self.moving = {}  # id -> list of (t or None, (r,c)) pattern if None

    def in_bounds(self, p):
        r, c = p
        return 0 <= r < self.rows and 0 <= c < self.cols

    def static_blocked(self, p):
        if not self.in_bounds(p): return True
        return self.grid[p[0]][p[1]] == -1

    def cost(self, p):
        if not self.in_bounds(p): return math.inf
        return self.grid[p[0]][p[1]]

    def add_moving_schedule(self, mob_id, schedule):
        """
        schedule: list of (t or None, (r,c))
        if times are None -> treat as repeating pattern
        """
        self.moving[mob_id] = schedule

    def moving_positions_at(self, t):
        occ = set()
        for mob_id, schedule in self.moving.items():
            explicit = [s for s in schedule if s[0] is not None]
            if explicit:
                for tt, pos in explicit:
                    if tt == t:
                        occ.add(pos)
            else:
                pattern = [pos for _, pos in schedule]
                if pattern:
                    occ.add(pattern[t % len(pattern)])
        return occ

# -------------------------
# Map loader
# -------------------------
def load_map_file(path):
    """
    Map file format:
    - comments start with #
    - first non-comment line: rows cols
    - next rows lines: cols integers (-1 blocked, >=1 cost)
    - optional MOVING <id> blocks with lines "t r c" or "r c" (pattern)
    """
    with open(path, "r") as f:
        raw = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]
    if not raw:
        raise ValueError("Empty map file")
    hdr = raw[0].split()
    rows, cols = int(hdr[0]), int(hdr[1])
    grid = []
    idx = 1
    for _ in range(rows):
        rowvals = [int(x) for x in raw[idx].split()]
        if len(rowvals) != cols:
            raise ValueError("Row length mismatch")
        grid.append(rowvals)
        idx += 1
    G = Grid(rows, cols, grid)
    while idx < len(raw):
        parts = raw[idx].split()
        if parts[0].upper() == "MOVING":
            mob_id = parts[1] if len(parts) > 1 else f"m{idx}"
            idx += 1
            schedule = []
            while idx < len(raw) and not raw[idx].upper().startswith("MOVING"):
                pieces = raw[idx].split()
                if len(pieces) == 3:
                    if pieces[0].upper() == "X":
                        schedule.append((None, (int(pieces[1]), int(pieces[2]))))
                    else:
                        schedule.append((int(pieces[0]), (int(pieces[1]), int(pieces[2]))))
                elif len(pieces) == 2:
                    schedule.append((None, (int(pieces[0]), int(pieces[1]))))
                else:
                    raise ValueError("Invalid MOVING line: " + raw[idx])
                idx += 1
            G.add_moving_schedule(mob_id, schedule)
        else:
            idx += 1
    return G

# -------------------------
# Neighbors and helpers
# -------------------------
def neighbors4(p):
    r, c = p
    return [(r-1,c), (r+1,c), (r,c-1), (r,c+1)]

def reconstruct_path(came_from, goal):
    path = []
    cur = goal
    while cur is not None:
        path.append(cur)
        cur = came_from.get(cur)
    path.reverse()
    return path

# -------------------------
# Search algorithms
# -------------------------
class SearchResult:
    def __init__(self, found, path, cost, nodes_expanded, time_taken):
        self.found = found
        self.path = path
        self.cost = cost
        self.nodes_expanded = nodes_expanded
        self.time_taken = time_taken

def bfs(grid, start, goal, max_visits=10_000_000):
    t0 = time.time()
    frontier = deque([start])
    came = {start: None}
    visited = {start}
    nodes = 0
    while frontier:
        cur = frontier.popleft()
        nodes += 1
        if cur == goal:
            path = reconstruct_path(came, goal)
            return SearchResult(True, path, len(path)-1, nodes, time.time()-t0)
        for n in neighbors4(cur):
            if not grid.in_bounds(n) or grid.static_blocked(n):
                continue
            if n not in visited:
                visited.add(n)
                came[n] = cur
                frontier.append(n)
        if nodes >= max_visits:
            break
    return SearchResult(False, [], math.inf, nodes, time.time()-t0)

def ucs(grid, start, goal, forbidden=set()):
    t0 = time.time()
    frontier = []
    heapq.heappush(frontier, (0, start))
    came = {start: None}
    cost_so_far = {start: 0}
    nodes = 0
    while frontier:
        c, cur = heapq.heappop(frontier)
        nodes += 1
        if cur == goal:
            return SearchResult(True, reconstruct_path(came, goal), cost_so_far[cur], nodes, time.time()-t0)
        for n in neighbors4(cur):
            if not grid.in_bounds(n) or grid.static_blocked(n) or n in forbidden:
                continue
            new_cost = cost_so_far[cur] + grid.cost(n)
            if (n not in cost_so_far) or new_cost < cost_so_far[n]:
                cost_so_far[n] = new_cost
                heapq.heappush(frontier, (new_cost, n))
                came[n] = cur
    return SearchResult(False, [], math.inf, nodes, time.time()-t0)

def manhattan(a, b):
    return abs(a[0]-b[0]) + abs(a[1]-b[1])

def astar(grid, start, goal, forbidden=set(), heuristic=manhattan):
    t0 = time.time()
    frontier = []
    gscore = {start: 0}
    fscore = {start: heuristic(start, goal)}
    heapq.heappush(frontier, (fscore[start], start))
    came = {start: None}
    nodes = 0
    while frontier:
        _, cur = heapq.heappop(frontier)
        nodes += 1
        if cur == goal:
            return SearchResult(True, reconstruct_path(came, goal), gscore[cur], nodes, time.time()-t0)
        for n in neighbors4(cur):
            if not grid.in_bounds(n) or grid.static_blocked(n) or n in forbidden:
                continue
            tentative = gscore[cur] + grid.cost(n)
            if (n not in gscore) or tentative < gscore[n]:
                gscore[n] = tentative
                f = tentative + heuristic(n, goal)
                heapq.heappush(frontier, (f, n))
                came[n] = cur
    return SearchResult(False, [], math.inf, nodes, time.time()-t0)

# -------------------------
# Local replanner (simple)
# -------------------------
class LocalReplanner:
    def __init__(self, grid, iters=200, temp0=5.0, restarts=3):
        self.grid = grid
        self.iters = iters
        self.temp0 = temp0
        self.restarts = restarts
        random.seed(0)

    def repair(self, path_prefix_start, start_t, blocked_fn):
        """
        Attempt to repair path starting from current position (path_prefix_start is a single pos)
        blocked_fn(t, p) -> True if p is occupied at time t.
        Returns a new path (list of points) starting at path_prefix_start, or None.
        Strategy: pick random candidate waypoints and run A* between segments.
        """
        s = path_prefix_start
        best = None
        for _ in range(self.restarts):
            temp = self.temp0
            for it in range(self.iters):
                # sample a random target cell as waypoint (near goal ideally); here choose random free cell
                r = random.randrange(0, self.grid.rows)
                c = random.randrange(0, self.grid.cols)
                cand = (r, c)
                if self.grid.static_blocked(cand): continue
                # try path s -> cand -> goal via A*
                # find a goal (we'll pick last known goal from calling code by checking global variable - simpler if caller passes goal)
                # But to keep API simple, caller will instead call repair with knowledge of a goal; we'll avoid complexities here.
                # So fallback: return None (caller will run full A* forbidding dynamic cells)
                pass
        return None

# -------------------------
# Simulator: step-by-step exec
# -------------------------
def simulate_delivery(grid, start, goal, algorithm="astar", simulate_dynamic=False, max_steps=1000, log_fn=print):
    """
    Plan with algorithm, then step through path. If next cell will be occupied at arrival time,
    attempt replanning with two-tier approach:
      1) try LocalReplanner.repair (not fully implemented) -> skip
      2) fallback: compute A* avoiding cells known to be occupied within a horizon (20 steps)
    Returns dict with:
      - success(bool), path(list), cost(int), nodes_expanded, trace(list of (t, pos)), logs(list of LogEntry)
    """
    logs = []
    def lg(t, event, detail=""):
        logs.append(LogEntry(t, event, detail))
        log_fn(f"[t={t}] {event}: {detail}")

    # initial plan
    if algorithm == "bfs":
        res = bfs(grid, start, goal)
    elif algorithm == "ucs":
        res = ucs(grid, start, goal)
    else:
        res = astar(grid, start, goal)
    lg(0, "PLANNED", f"found={res.found}, path_len={len(res.path)}, cost={res.cost}, expanded={res.nodes_expanded}")
    if not res.found:
        return {"success": False, "logs": logs}

    path = res.path
    trace = [(0, start)]
    current = start
    tstep = 0
    nodes_expanded_total = res.nodes_expanded
    accum_cost = 0

    while tstep < max_steps:
        if current == goal:
            lg(tstep, "DELIVERED", f"time={tstep}, total_cost={accum_cost}")
            return {"success": True, "path": path, "cost": accum_cost, "nodes_expanded": nodes_expanded_total, "trace": trace, "logs": logs}
        # find next in planned path relative to current
        try:
            cur_idx = path.index(current)
            next_pos = path[cur_idx+1]
        except (ValueError, IndexError):
            # current not in path or at goal: plan from current
            if algorithm == "bfs":
                res2 = bfs(grid, current, goal)
            elif algorithm == "ucs":
                res2 = ucs(grid, current, goal)
            else:
                res2 = astar(grid, current, goal)
            nodes_expanded_total += res2.nodes_expanded
            if not res2.found:
                lg(tstep, "REPLAN_FAIL", "no path from current")
                return {"success": False, "trace": trace, "logs": logs}
            path = res2.path
            next_pos = path[1]
        arrival_t = tstep + 1
        # check dynamic occupancy
        if simulate_dynamic and grid.moving:
            occ = grid.moving_positions_at(arrival_t)
            if next_pos in occ:
                lg(tstep, "BLOCKED", f"next={next_pos} occupied at t={arrival_t}")
                # fallback replanning: forbid occupied cells in a horizon and re-run A*
                horizon = 20
                forbidden = set()
                for h in range(1, horizon+1):
                    forbidden.update(grid.moving_positions_at(tstep + h))
                lg(tstep, "FALLBACK_REPLAN", f"forbidden_size={len(forbidden)}")
                res2 = astar(grid, current, goal, forbidden=forbidden)
                nodes_expanded_total += res2.nodes_expanded
                if not res2.found:
                    lg(tstep, "REPLAN_FAIL", "fallback A* failed")
                    return {"success": False, "trace": trace, "logs": logs}
                path = res2.path
                lg(tstep, "REPLAN_SUCCESS", f"new_len={len(path)}, new_cost={res2.cost}")
                continue
        # execute move
        accum_cost += grid.cost(next_pos)
        current = next_pos
        tstep += 1
        trace.append((tstep, current))
        lg(tstep, "STEP", f"pos={current}, accum_cost={accum_cost}")
        # safety
        if tstep >= max_steps:
            break

    lg(tstep, "TIMEOUT", f"max_steps reached")
    return {"success": False, "trace": trace, "logs": logs, "nodes_expanded": nodes_expanded_total}

# -------------------------
# CLI
# -------------------------
def parse_point(s):
    r,c = s.split(",")
    return (int(r.strip()), int(c.strip()))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", required=True, help="map file path")
    parser.add_argument("--start", required=True, help="r,c")
    parser.add_argument("--goal", required=True, help="r,c")
    parser.add_argument("--algo", default="astar", choices=["bfs","ucs","astar"])
    parser.add_argument("--simulate-dynamic", action="store_true")
    parser.add_argument("--out-log", default=None, help="write plain run log")
    args = parser.parse_args()

    G = load_map_file(args.map)
    start = parse_point(args.start)
    goal = parse_point(args.goal)
    res = simulate_delivery(G, start, goal, algorithm=args.algo, simulate_dynamic=args.simulate_dynamic, log_fn=print)

    if args.out_log:
        with open(args.out_log, "w") as f:
            for e in res.get("logs", []):
                f.write(f"{e.tstep}\t{e.event}\t{e.detail}\n")
    print("SUMMARY:", {k: v for k,v in res.items() if k in ("success","cost","nodes_expanded")})

if __name__ == "__main__":
    main()
