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
print("Starting with all 4 directions...")
m.start()
last_phase = ""
for i in range(20):
    time.sleep(3)
    snap = m.get_dashboard_snapshot()
    phase = snap["controller"]["phase_state"]
    if phase != last_phase:
        print(f"Phase changed: {phase}")
        last_phase = phase
    for d in ["North", "South", "East", "West"]:
        pd = snap["per_direction"][d]
        cam = snap["cameras"][d]
        if pd["offline"]:
            continue
        print(f"  {d}: signal={pd['signal']} paused={pd.get('paused')} frames={cam['frames_read']}/{cam['frame_count']} count={pd['vehicle_count']}")
    print()
m.stop()
