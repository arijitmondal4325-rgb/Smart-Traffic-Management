import time, shutil
from pathlib import Path
from traffic.manager import TrafficManager
from config import UPLOADS_DIR

if UPLOADS_DIR.exists():
    shutil.rmtree(UPLOADS_DIR)
UPLOADS_DIR.mkdir(parents=True)

for d in ["north", "south", "east", "west"]:
    if Path(f"{d}.mp4").exists():
        (UPLOADS_DIR / f"{d}.mp4").write_bytes(Path(f"{d}.mp4").read_bytes())

m = TrafficManager(policy_mode="fixed")
m.start()
# Wait for first phase switch
for i in range(20):
    time.sleep(3)
    snap = m.get_dashboard_snapshot()
    for d in ["North", "South", "East", "West"]:
        pd = snap["per_direction"][d]
        frame = snap["frames"].get(d)
        if pd["offline"]:
            continue
        print(f"  {d}: signal={pd['signal']} paused={pd.get('paused')} frame={'yes' if frame is not None else 'no'}")
    print()
    if snap["controller"]["switch_count"] > 0:
        print("*** PHASE SWITCHED ***")
        break
m.stop()
