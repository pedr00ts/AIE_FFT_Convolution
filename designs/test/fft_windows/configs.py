# (name, point size, blocks per firing, inverse?, shift[, cascade length]): the sizes of the
# full-length designs, smaller windows of the same point sizes, and alternatives to 4 x 1,024,
# whose first block came out wrong on the AI Engine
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
