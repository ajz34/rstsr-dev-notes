import numpy as np
import time

def fp(x):
    x = x.reshape(-1)
    a = np.cos(np.arange(x.size, dtype=np.float64))
    return x @ a

def test_sum():
    t = time.time()
    a = np.arange(64.0 * 4096.0 * 4096.0).reshape((64, 4096, 4096))
    print(f"creation time: {(time.time() - t) * 1000:.3f} ms")  #  890 msec
    
    print("=== sum all ===")
    for i in range(10):
        t = time.time()
        s = np.sum(a)
        print(f"sum time: {(time.time() - t) * 1000:.3f} ms")  # 195 msec
        if i == 0:
            print(f"sum_result: {s}")

    print("=== sum axes -1 ===")
    for i in range(10):
        t = time.time()
        s = np.sum(a, axis=-1)
        print(f"sum time: {(time.time() - t) * 1000:.3f} ms")  # 210 msec
        if i == 0:
            print(f"fp: {fp(s)}")

    print("=== sum axes -2 ===")
    for i in range(10):
        t = time.time()
        s = np.sum(a, axis=-2)
        print(f"sum time: {(time.time() - t) * 1000:.3f} ms")  # 270 msec
        if i == 0:
            print(f"fp: {fp(s)}")

    print("=== sum axes -3 ===")
    for i in range(10):
        t = time.time()
        s = np.sum(a, axis=-3)
        print(f"sum time: {(time.time() - t) * 1000:.3f} ms")  # 480-530 msec
        if i == 0:
            print(f"fp: {fp(s)}")


def test_vecdot():
    a = np.arange(65536.0 * 2048.0).reshape((2048, 65536))
    b = np.arange(65536.0 * 2048.0).reshape((2048, 65536))
    
    print("=== by element-dot then sum axes 0 ===")
    for i in range(10):
        t = time.time()
        s = np.sum(a * b, axis=0)  # 135 msec
        print(f"vecdot time: {(time.time() - t) * 1000:.3f} ms")
        if i == 0:
            print(f"fp: {fp(s)}")
    
    print("=== element-dot only ===")
    for i in range(10):
        t = time.time()
        s = a * b  # 105 msec
        print(f"vecdot time: {(time.time() - t) * 1000:.3f} ms")
        if i == 0:
            print(f"fp: {fp(s)}")

    print("=== sum axes 0 only ===")
    for i in range(10):
        t = time.time()
        s = np.sum(a, axis=0)  # 30 msec
        print(f"vecdot time: {(time.time() - t) * 1000:.3f} ms")
        if i == 0:
            print(f"fp: {fp(s)}")
            
    print("=== einsum (axes 0) ===")
    for i in range(10):
        t = time.time()
        s = np.einsum('ij,ij->j', a, b)  # 50 msec
        print(f"einsum time: {(time.time() - t) * 1000:.3f} ms")
        if i == 0:
            print(f"fp: {fp(s)}")
            
    print("=== einsum (axes 1) ===")
    for i in range(10):
        t = time.time()
        s = np.einsum('ij,ij->i', a, b)  # 50 msec
        print(f"einsum time: {(time.time() - t) * 1000:.3f} ms")
        if i == 0:
            print(f"fp: {fp(s)}")

    print("=== vecdot (axes 0) ===")
    for i in range(10):
        t = time.time()
        s = np.vecdot(a, b, axis=0)  # 1330 msec
        print(f"vecdot time: {(time.time() - t) * 1000:.3f} ms")
        if i == 0:
            print(f"fp: {fp(s)}")
    
    print("=== vecdot (axes 1) ===")
    for i in range(10):
        t = time.time()
        s = np.vecdot(a, b, axis=1)  # 40 msec
        print(f"vecdot time: {(time.time() - t) * 1000:.3f} ms")
        if i == 0:
            print(f"fp: {fp(s)}")

if __name__ == "__main__":
    test_sum()
