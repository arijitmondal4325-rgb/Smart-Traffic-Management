import time, shutil
from pathlib import Path
from traffic.manager import TrafficManager
from config import UPLOADS_DIR

if UPLOADS_DIR.exists():
    shutil.rmtree(UPLOADS_DIR)
UPLOADS_DIR.mkdir(parents=True)
(UPLOADS_DIR / "north.mp4").write_bytes(Path("north.mp4").read_bytes())

m = TrafficManager(policy_mode="fixed")
m.start()
time.sleep(8)
snap = m.get_dashboard_snapshot()
print(f"ticks: {snap['ticks']}")
print(f"sim_time: {snap['sim_time']}")
pd = snap["per_direction"]
print(f"North count: {pd['North']['vehicle_count']}, waiting: {pd['North']['waiting_vehicle_count']}")
print(f"North total_wait: {pd['North']['total_waiting_time']}")
print(f"North signal: {pd['North']['signal']}")
print(f"North offline: {pd['North']['offline']}")
print(f"frame shape: {snap['frames']['North'].shape if snap['frames']['North'] is not None else None}")
print(f"history len: {len(m.get_history())}")
m.stop()
