"""Optional pause between inference batches on shared workstations."""

import os
import time


def throttle(m):
    seconds = float(os.getenv("HIVE_PAUSE", "0"))
    if seconds and m.dev.type == "cuda":

        def pause(module, args, outputs):
            m.torch.cuda.synchronize(m.dev)
            time.sleep(seconds)

        m.core.register_forward_hook(pause)
