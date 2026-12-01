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
time.sleep(10)
snap = m.get_dashboard_snapshot()
print(f"ticks: {snap['ticks']}, sim_time: {snap['sim_time']}")
print(f"cameras: {snap['cameras']}")
print(f"per_direction counts: {{d: pd['vehicle_count'] for d, pd in snap['per_direction'].items()}}")
print(f"history len: {len(m.get_history())}")

# Check if worker is doing anything
import threading
for t in threading.enumerate():
    if t.name and "worker" in t.name.lower():
        print(f"Worker thread: {t.name}, alive: {t.is_alive()}")

m.stop()
