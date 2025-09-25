import pytest
from delivery_agent import load_map_file, bfs, ucs, astar, path_cost

def test_small_map_astar():
    G = load_map_file("maps/map_small.txt")
    start, goal = (0,0), (6,6)
    res = astar(G, start, goal)
    assert res.found, "A* should find a path on small map"

def test_small_map_ucs():
    G = load_map_file("maps/map_small.txt")
    start, goal = (0,0), (6,6)
    res = ucs(G, start, goal)
    assert res.found

def test_small_map_bfs():
    G = load_map_file("maps/map_small.txt")
    start, goal = (0,0), (6,6)
    res = bfs(G, start, goal)
    assert res.found
