"""
Cross-process exclusive GPU lock wrapper for Blender 5.3 + RTX 2070 (8GB VRAM).
Allows parallel V3 benchmark tracks (Carbon / Argon / Neon) to invoke Blender OptiX
safely without simultaneous VRAM contention or OOM crashes.

Usage:
    python scripts/run_blender_locked.py <path_to_blender_script.py> [-- extra args...]
"""
import os
import sys
import time
import subprocess
import msvcrt

BLENDER_EXE = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
LOCK_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".blender_gpu.lock")


def main():
    if len(sys.argv) < 2:
        print("Usage: python run_blender_locked.py <script.py> [args...]", file=sys.stderr)
        sys.exit(2)

    script_path = os.path.abspath(sys.argv[1])
    extra_args = sys.argv[2:]
    if not os.path.isfile(script_path):
        print(f"ERROR: Script not found: {script_path}", file=sys.stderr)
        sys.exit(2)

    os.makedirs(os.path.dirname(LOCK_FILE), exist_ok=True)
    lock_fh = open(LOCK_FILE, "a+")
    waited = 0
    while True:
        try:
            lock_fh.seek(0)
            msvcrt.locking(lock_fh.fileno(), msvcrt.LK_NBLCK, 1)
            break
        except OSError:
            if waited == 0:
                print(f"[GPULock] Waiting for RTX 2070 OptiX lock before running {os.path.basename(script_path)}...", flush=True)
            time.sleep(2.0)
            waited += 2

    try:
        t0 = time.time()
        cmd = [BLENDER_EXE, "--background", "--python", script_path] + extra_args
        print(f"[GPULock] Acquired RTX 2070 lock (waited {waited}s). Launching: {os.path.basename(script_path)}", flush=True)
        proc = subprocess.run(cmd)
        dt = time.time() - t0
        print(f"[GPULock] Finished {os.path.basename(script_path)} in {dt:.1f}s (exit={proc.returncode})", flush=True)
        sys.exit(proc.returncode)
    finally:
        try:
            lock_fh.seek(0)
            msvcrt.locking(lock_fh.fileno(), msvcrt.LK_UNLCK, 1)
        except Exception:
            pass
        lock_fh.close()


if __name__ == "__main__":
    main()
