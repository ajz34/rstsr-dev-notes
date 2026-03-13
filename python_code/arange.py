import numpy as np
import time

if __name__ == "__main__":
    start_out = time.time()
    for _ in range(10):
        start = time.time()
        arr = np.arange(64.0 * 4096 * 4096, dtype=np.float64)
        end = time.time()
        print(f"Time taken: {(end - start) * 1000:.3f} msec")
    print(f"Total time taken: {(time.time() - start_out) * 1000:.3f} msec")
