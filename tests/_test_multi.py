import time, shutil
from pathlib import Path
from traffic.manager import TrafficManager
from config import UPLOADS_DIR

if UPLOADS_DIR.exists():
    shutil.rmtree(UPLOADS_DIR)
UPLOADS_DIR.mkdir(parents=True)

# Upload NORTH + SOUTH + EAST (not west)
for d in ["north", "south", "east"]:
    (UPLOADS_DIR / f"{d}.mp4").write_bytes(Path(f"{d}.mp4").read_bytes())

m = TrafficManager(policy_mode="fixed")
print("Cameras:", {d: v["offline"] for d, v in m.cameras.info().items()})
m.start()
time.sleep(8)
snap = m.get_dashboard_snapshot()
print(f"\nAfter 8s: ticks={snap['ticks']}, sim_time={snap['sim_time']}")
for d in ["North", "South", "East", "West"]:
    pd = snap["per_direction"][d]
    print(f"  {d}: offline={pd['offline']}, count={pd['vehicle_count']}, wait={pd['total_waiting_time']:.1f}, signal={pd['signal']}")
print(f"Frames: {{d: 'yes' if snap['frames'][d] is not None else 'no' for d in ['North','South','East','West']}}")
print(f"History: {len(m.get_history())}")
m.stop()
