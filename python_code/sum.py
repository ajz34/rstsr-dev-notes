import numpy as np
import time

if __name__ == "__main__":
    t = time.time()
    a = np.arange(64.0 * 4096.0 * 4096.0).reshape((64, 4096, 4096))
    print("Time to create array:", time.time() - t)

    for i in range(10):
        t = time.time()
        s = np.sum(a, axis=-2)
        print("Time to sum array:", time.time() - t)

