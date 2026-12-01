import time, shutil
from pathlib import Path
from traffic.manager import TrafficManager
from config import UPLOADS_DIR, DIRECTIONS

# Clean and add north video
if UPLOADS_DIR.exists():
    shutil.rmtree(UPLOADS_DIR)
UPLOADS_DIR.mkdir(parents=True)
(UPLOADS_DIR / "north.mp4").write_bytes(Path("north.mp4").read_bytes())

m = TrafficManager(policy_mode="fixed")
print("Cameras:", {d: v["offline"] for d, v in m.cameras.info().items()})
print("Registries:", {d: r.vehicle_count for d, r in m.registries.items()})

m.start()
time.sleep(5)
snap = m.get_dashboard_snapshot()
print(f"\nAfter 5s:")
print(f"  running: {snap['running']}")
print(f"  ticks: {snap['ticks']}")
print(f"  sim_time: {snap['sim_time']}")
print(f"  frames: {snap['frames']}")
print(f"  per_direction: {{d: pd['vehicle_count'] for d, pd in snap['per_direction'].items()}}")
print(f"  history len: {len(m.get_history())}")

# Check worker thread
print(f"\nWorker alive: {m._worker.is_alive() if m._worker else 'None'}")
print(f"Worker exception: {m._worker_exc}")

m.stop()
