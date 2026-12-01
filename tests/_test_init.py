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
time.sleep(1)
snap = m.get_dashboard_snapshot()
for d in ["North", "South", "East", "West"]:
    pd = snap["per_direction"][d]
    cam = snap["cameras"][d]
    frame = snap["frames"][d]
    print(f"  {d}: signal={pd['signal']} paused={pd.get('paused')} frame={'yes' if frame is not None else 'no'} frames_read={cam['frames_read']} count={pd['vehicle_count']}")
m.stop()
