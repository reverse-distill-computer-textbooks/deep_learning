"""Compare direct 2-D cross-correlation with patch extraction + dot product."""

def direct(x, k, pad, stride):
    n = 1 + (3 + 2*pad - 2) // stride
    def at(y, x_index):
        return x[3*y+x_index] if 0 <= y < 3 and 0 <= x_index < 3 else 0
    return [sum(k[2*dy+dx]*at(y*stride+dy-pad, z*stride+dx-pad)
                for dy in range(2) for dx in range(2))
            for y in range(n) for z in range(n)]


def patches(x, k, pad, stride):
    n = 3 + 2*pad
    a = [[0]*n for _ in range(n)]
    for row in range(3):
        a[pad+row][pad:pad+3] = x[row*3:row*3+3]
    rows = [a[y][z:z+2] + a[y+1][z:z+2]
            for y in range(0, n-1, stride) for z in range(0, n-1, stride)]
    return [sum(u*v for u, v in zip(row, k)) for row in rows]


if __name__ == "__main__":
    cases = 0
    for bits in range(512):
        x = [(bits >> j) & 1 for j in range(9)]
        for weights in range(16):
            k = [2*((weights >> j) & 1)-1 for j in range(4)]
            for pad, stride in [(0, 1), (1, 1), (1, 2)]:
                assert direct(x,k,pad,stride) == patches(x,k,pad,stride)
                cases += 1
    x = [1, 0, 0, 0, 0, 0, 0, 0, 0]
    assert direct(x,[1,2,3,4],0,1) == [1,0,0,0]
    assert direct(x,[4,3,2,1],0,1) == [4,0,0,0]
    assert cases == 24576
    print("24,576 cross-correlation cases match extracted patches; kernel orientation checked")
