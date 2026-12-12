"""Exact minimum spanning tree weight.

Reads the single .in file in MAKEFUN_INPUT_DIR (default /input) and
writes the answer to the same-named .out file in MAKEFUN_OUTPUT_DIR
(default /output): the MST total weight, or -1 if disconnected.

Method: Kruskal with union-find (path halving, union by size), tuned
for CPU time:
- parse with map(int, data.split()), the fastest stdlib text parse;
- pack each edge into one int (w << 32) | (u << 16) | v so sorting
  compares plain ints instead of tuples (n <= 50000 < 2**16 and
  w < 2**62, so the packing is exact and order-preserving);
- if sampled weights are all tiny, bucket edges by weight instead of
  sorting (counting sort), which wins when weights repeat heavily;
- if the graph is very dense (m >> n), partition edges around a
  sampled median and sort/scan the light half first, sorting the
  heavy half only if the light half does not already span.
Self-loops are harmless: their endpoints always share a root.
"""

import os


def scan(edges, parent, size, state):
    """Scan packed edges in weight order, unioning as we go.

    state is [total, need]; updated in place. Returns the total once
    need reaches 0, else None (caller may feed more edges).
    """
    total, need = state
    for e in edges:
        e, v = divmod(e, 65536)
        w, u = divmod(e, 65536)
        ru = parent[u]
        if ru != u:
            while parent[ru] != ru:
                parent[ru] = parent[parent[ru]]
                ru = parent[ru]
            parent[u] = ru
        rv = parent[v]
        if rv != v:
            while parent[rv] != rv:
                parent[rv] = parent[parent[rv]]
                rv = parent[rv]
            parent[v] = rv
        if ru != rv:
            if size[ru] < size[rv]:
                ru, rv = rv, ru
            parent[rv] = ru
            size[ru] += size[rv]
            total += w
            need -= 1
            if need == 0:
                return total
    state[0] = total
    state[1] = need
    return None


def solve(nums):
    n, m = nums[0], nums[1]
    if n == 1:
        return 0
    if m < n - 1:
        return -1
    parent = list(range(n))
    size = [1] * n
    state = [0, n - 1]
    # Small-weight fast path: sample every 16th weight first so the
    # check costs almost nothing on large-weight inputs.
    if m > 5000 and max(nums[4::48]) < 1024:
        max_w = max(nums[4::3])
        if max_w < 1024:
            buckets = [[] for _ in range(max_w + 1)]
            it = iter(nums)
            next(it)
            next(it)
            for u, v, w in zip(it, it, it):
                buckets[w].append((w << 32) | (u << 16) | v)
            for bucket in buckets:
                result = scan(bucket, parent, size, state)
                if result is not None:
                    return result
            return -1
    it = iter(nums)
    next(it)
    next(it)
    edges = [(w << 32) | (u << 16) | v for u, v, w in zip(it, it, it)]
    if m > 10 * n and m > 20000:
        # Dense: the tree is almost surely inside the light half, so
        # sort/scan that first and only sort the rest if needed.
        sample = edges[::16]
        sample.sort()
        pivot = sample[len(sample) // 2]
        light = [e for e in edges if e <= pivot]
        heavy = [e for e in edges if e > pivot]
        light.sort()
        result = scan(light, parent, size, state)
        if result is not None:
            return result
        heavy.sort()
        result = scan(heavy, parent, size, state)
        return -1 if result is None else result
    edges.sort()
    result = scan(edges, parent, size, state)
    return -1 if result is None else result


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = next(f for f in os.listdir(in_dir) if f.endswith(".in"))
    with open(os.path.join(in_dir, name), "rb") as fh:
        nums = list(map(int, fh.read().split()))
    ans = solve(nums)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
        fh.write(str(ans) + "\n")


if __name__ == "__main__":
    main()
