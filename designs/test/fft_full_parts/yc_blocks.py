import numpy as np
L = lambda p: np.array([int(v) for l in open(p) if not l.startswith("T") for v in l.split()])
x, a = L("x86simulator_output/data/yc.txt"), L("aiesimulator_output/data/yc.txt")
print("differing values per block of 1024 (2048 values), per firing:")
print((x != a).reshape(4, 4, 2048).sum(axis=2))
