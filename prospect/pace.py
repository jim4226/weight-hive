"""Optional local pacing between inference batches. No hardware settings are changed."""

import os
import shutil
import subprocess
import time


def throttle(m):
    delay = float(os.getenv("HIVE_PAUSE", "0"))
    threshold = float(os.getenv("HIVE_TEMP_C", "0"))
    if not (delay or threshold) or m.dev.type != "cuda":
        return
    monitor = shutil.which("nvidia-smi")
    if threshold and not monitor:
        raise RuntimeError("HIVE_TEMP_C requires nvidia-smi")
    calls = 0
    maximum = 0.0

    def pause(module, args):
        nonlocal calls, maximum
        m.torch.cuda.synchronize(m.dev)
        time.sleep(delay)
        if not threshold:
            return
        start = time.monotonic()
        while True:
            cmd = [
                monitor,
                "--query-gpu=temperature.gpu",
                "--format=csv,noheader,nounits",
                "-i",
                str(m.torch.cuda.current_device()),
            ]
            temp = float(subprocess.check_output(cmd, timeout=10, text=True).strip())
            maximum = max(maximum, temp)
            if temp < threshold:
                break
            if time.monotonic() - start > 150:
                raise RuntimeError("Paused for cooling. Resume the command later.")
            time.sleep(0.6)
        calls += 1
        if calls % 100 == 0:
            print("Paced", calls, "batches. Highest pre-batch sample", maximum, flush=True)

    m.core.register_forward_pre_hook(pause)
