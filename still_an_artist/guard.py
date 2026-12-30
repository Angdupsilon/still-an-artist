"""Being a good neighbour on a shared machine.

The Sparks share one pool of memory between CPU and GPU, and other people's jobs there can
grow by tens of gigabytes in seconds. A Guard makes our job the first to leave.
"""


def free_gb(path="/proc/meminfo"):
    """Memory the machine could still hand out, or None where Linux doesn't say (a Mac)."""
    try:
        with open(path) as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024**2
    except FileNotFoundError:
        pass
    return None


class LowMemory(RuntimeError):
    pass


class Guard:
    def __init__(self, cap_gb: float, min_free_gb: float, start_gb: float = 20):
        """`cap_gb` limits our GPU memory. Starting needs `start_gb` free, and `check` raises
        once the machine has less than `min_free_gb` left."""
        import torch  # here, so render workers that import this file don't load it

        self.min_free_gb = min_free_gb
        if torch.cuda.is_available():
            total = torch.cuda.get_device_properties(0).total_memory / 1024**3
            torch.cuda.set_per_process_memory_fraction(min(1.0, cap_gb / total))
        free = free_gb()
        if free is not None and free < start_gb:
            raise LowMemory(f"only {free:.0f} GB free; not starting")

    def check(self):
        free = free_gb()
        if free is not None and free < self.min_free_gb:
            raise LowMemory(f"only {free:.1f} GB free on this machine")
