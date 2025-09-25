# Autonomous Delivery Agent (CSA2001)

Run planners:
python delivery_agent.py --map maps/map_dynamic.txt --start 0,0 --goal 8,8 --algo astar --simulate-dynamic

Visualize:
python visualize.py --map maps/map_dynamic.txt --start 0,0 --goal 8,8 --algo astar --simulate-dynamic --out demo.mp4

Run experiments:
python run_experiments.py

Run tests:
pytest

