#!/usr/bin/env python3
"""
Simple visualizer for a run of delivery_agent.simulate_delivery.

Usage:
  python visualize.py --map maps/map_dynamic.txt --start 0,0 --goal 8,8 --algo astar --simulate-dynamic --out animation.mp4

Requires matplotlib, numpy.
"""
import argparse
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
from delivery_agent import load_map_file, simulate_delivery
import numpy as np
import os

def draw_frame(ax, G, agent_pos, path=None, moving_positions=None, start=None, goal=None):
    ax.clear()
    ax.set_xticks([])
    ax.set_yticks([])
    rows, cols = G.rows, G.cols
    # draw grid
    grid_arr = np.array(G.grid)
    # static obstacles in black
    ax.imshow(np.where(grid_arr==-1, 0.0, 1.0), cmap="gray_r", origin="upper")
    # overlay cost as faint text
    for r in range(rows):
        for c in range(cols):
            if grid_arr[r, c] != -1:
                ax.text(c, r, str(int(grid_arr[r,c])), ha="center", va="center", fontsize=6, color="black")
    # draw moving obstacles
    if moving_positions:
        for p in moving_positions:
            r,c = p
            rect = patches.Rectangle((c-0.5, r-0.5), 1,1, linewidth=1, edgecolor='red', facecolor='red', alpha=0.6)
            ax.add_patch(rect)
    # draw path
    if path:
        xs = [p[1] for p in path]
        ys = [p[0] for p in path]
        ax.plot(xs, ys, linestyle='--', marker='o', color='cyan')
    # agent
    if agent_pos:
        ax.add_patch(patches.Circle((agent_pos[1], agent_pos[0]), 0.3, color='green'))
    if start:
        ax.add_patch(patches.Rectangle((start[1]-0.5, start[0]-0.5),1,1, edgecolor='green', facecolor='none', linewidth=1.5))
    if goal:
        ax.add_patch(patches.Rectangle((goal[1]-0.5, goal[0]-0.5),1,1, edgecolor='blue', facecolor='none', linewidth=1.5))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--goal", required=True)
    parser.add_argument("--algo", default="astar")
    parser.add_argument("--simulate-dynamic", action="store_true")
    parser.add_argument("--out", default="run_animation.mp4")
    parser.add_argument("--fps", type=int, default=3)
    args = parser.parse_args()

    G = load_map_file(args.map)
    start = tuple(map(int, args.start.split(",")))
    goal = tuple(map(int, args.goal.split(",")))

    res = simulate_delivery(G, start, goal, algorithm=args.algo, simulate_dynamic=args.simulate_dynamic, log_fn=lambda *a, **k: None)
    trace = res.get("trace", [])
    # prepare frames: determine max timestep
    max_t = max([t for t,_ in trace]) if trace else 0

    # collect moving positions per timestep (if any)
    moving_by_t = {}
    if args.simulate_dynamic and G.moving:
        for t in range(0, max_t+10):
            moving_by_t[t] = G.moving_positions_at(t)

    fig, ax = plt.subplots(figsize=(6,6))

    # animate
    frames = []
    for (t, pos) in trace:
        path = res.get("path", None)
        occ = moving_by_t.get(t, set()) if moving_by_t else set()
        def make_frame():
            draw_frame(ax, G, pos, path=path, moving_positions=occ, start=start, goal=goal)
        frames.append(make_frame)

    # if no trace (failure) make at least 1 frame
    if not frames:
        frames = [lambda: draw_frame(ax, G, start, path=None, moving_positions=None, start=start, goal=goal)]

    def update(i):
        ax.clear()
        frames[i]()
        ax.set_title(f"t={i}")
        return []

    ani = animation.FuncAnimation(fig, update, frames=len(frames), interval=1000//args.fps, repeat=False)
    # save
    out = args.out
    if out.endswith(".mp4"):
        Writer = animation.writers['ffmpeg']
        writer = Writer(fps=args.fps, metadata=dict(artist='me'), bitrate=1800)
        ani.save(out, writer=writer)
    elif out.endswith(".gif"):
        ani.save(out, writer='imagemagick', fps=args.fps)
    else:
        # fallback: save frames as PNG files
        os.makedirs(out, exist_ok=True)
        for i in range(len(frames)):
            ax.clear()
            frames[i]()
            ax.set_title(f"t={i}")
            plt.savefig(f"{out}/frame_{i:03d}.png")

    print("Saved animation to", out)

if __name__ == "__main__":
    main()
