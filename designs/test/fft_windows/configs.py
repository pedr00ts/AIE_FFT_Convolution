# (name, point size, blocks per firing, inverse?, shift[, cascade length]): the window sizes the
# full designs use, with smaller windows of the same point sizes around them, and alternatives
# for 4 x 1,024, which came out with its first block wrong on the AI Engine
ITER = 2

def unpack(c):
    name, n, fr, inv, sh = c[:5]
    return name, n, fr, inv, sh, (c[5] if len(c) > 5 else 1)
CONFIGS = [
    ("i1024x4", 1024, 4, 1, 8),
    ("i256x8",  256,  8, 1, 6),
    ("i256x16", 256, 16, 1, 6),
    ("i1024x4b",  1024, 4, 1, 8),
    ("i1024x4s10", 1024, 4, 1, 10),
]
