import time, shutil
from pathlib import Path
from traffic.manager import TrafficManager
from config import UPLOADS_DIR

if UPLOADS_DIR.exists():
    shutil.rmtree(UPLOADS_DIR)
UPLOADS_DIR.mkdir(parents=True)

# Upload north + south
for d in ["north", "south"]:
    (UPLOADS_DIR / f"{d}.mp4").write_bytes(Path(f"{d}.mp4").read_bytes())

m = TrafficManager(policy_mode="fixed")
print("Start: north + south")
m.start()
time.sleep(2)
for _ in range(5):
    snap = m.get_dashboard_snapshot()
    for d in ["North", "South"]:
        pd = snap["per_direction"][d]
        cam = snap["cameras"][d]
        print(f"  {d}: signal={pd['signal']} paused={pd.get('paused')} frames={cam['frames_read']}/{cam['frame_count']} count={pd['vehicle_count']}")
    print()
    time.sleep(1)
m.stop()
