import time, shutil
from pathlib import Path
from traffic.manager import TrafficManager
from config import UPLOADS_DIR

if UPLOADS_DIR.exists():
    shutil.rmtree(UPLOADS_DIR)
UPLOADS_DIR.mkdir(parents=True)

for d in ["north", "south", "east"]:
    if Path(f"{d}.mp4").exists():
        (UPLOADS_DIR / f"{d}.mp4").write_bytes(Path(f"{d}.mp4").read_bytes())

m = TrafficManager(policy_mode="fixed")
m.start()
print("Waiting for phase switch (42s green)...")
last_switch = 0
while m.running:
    time.sleep(5)
    snap = m.get_dashboard_snapshot()
    if snap["controller"]["switch_count"] != last_switch:
        print(f"SWITCH #{snap["controller"]["switch_count"]} at tick={snap["ticks"]}")
        for d in ["North", "South", "East"]:
            pd = snap["per_direction"][d]
            frame = snap["frames"].get(d)
            has_frame = frame is not None
            print(f"  {d}: signal={pd["signal"]} paused={pd.get("paused")} frame={has_frame}")
        last_switch = snap["controller"]["switch_count"]
    if snap["active_finished"]:
        break
m.stop()
print("Done")
