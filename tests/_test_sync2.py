import time, shutil
from pathlib import Path
from traffic.manager import TrafficManager
from config import UPLOADS_DIR

if UPLOADS_DIR.exists():
    shutil.rmtree(UPLOADS_DIR)
UPLOADS_DIR.mkdir(parents=True)

for d in ["north", "south"]:
    (UPLOADS_DIR / f"{d}.mp4").write_bytes(Path(f"{d}.mp4").read_bytes())

m = TrafficManager(policy_mode="fixed")
print("Start: north + south (NS green initially)")
m.start()
last_switch = 0
while time.time() < time.time() + 120 and m.running:
    snap = m.get_dashboard_snapshot()
    if snap["ticks"] % 50 == 0:
        for d in ["North", "South"]:
            pd = snap["per_direction"][d]
            cam = snap["cameras"][d]
            print(f"  tick={snap['ticks']} {d}: signal={pd['signal']} paused={pd.get('paused')} frames={cam['frames_read']}/{cam['frame_count']}")
        if snap["controller"]["switch_count"] != last_switch:
            print(f"  *** SWITCH #{snap['controller']['switch_count']} ***")
            last_switch = snap["controller"]["switch_count"]
        print()
    time.sleep(1)

m.stop()
