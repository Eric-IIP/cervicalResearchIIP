import numpy as np
from scipy.ndimage import gaussian_filter1d
# class id -> (group, level). group: 1 = body, 2 = arch, 0 = background. level 0..4 = C2..C6 top to bottom.
CLASS_MAP = {
    # arches (group 2), C2 to C6 top to bottom
    1: (2, 0), 3: (2, 1), 5: (2, 2), 7: (2, 3), 9: (2, 4),
    # bodies (group 1), C2 to C6 top to bottom
    2: (1, 0), 4: (1, 1), 6: (1, 2), 8: (1, 3), 10: (1, 4),
}
NUM_CLASSES, L = 11, 5

GROUP = np.zeros(NUM_CLASSES, np.int8)
for c, (g, l) in CLASS_MAP.items():
    GROUP[c] = g
ID_OF = {g: np.array([c for c, (gg, l) in sorted(CLASS_MAP.items(), key=lambda t: t[1][1]) if gg == g])
         for g in (1, 2)} if CLASS_MAP else {}

def decode_probs(prob, reverse=False, beta=0.0, eps=1e-6, sigma_x = 10.0):
    """prob: [C,H,W] softmax (numpy, sums to 1 over C). Returns [H,W] int mask.
    reverse: True if C2 is at the bottom of the image. beta: cost per level change (>0 favors long runs)."""
    assert CLASS_MAP and all(len(ID_OF[g]) == L for g in (1, 2)), "fill in CLASS_MAP"
    if reverse:
        prob = prob[:, ::-1]
    C, H, W = prob.shape
    gp = np.stack([prob[GROUP[:C] == g].sum(0) for g in (0, 1, 2)])
    grp = gp.argmax(0)                                   # bg / body / arch map from the network itself
    out = np.zeros((H, W), np.int64)
    for g in (1, 2):
        lp = np.log(prob[ID_OF[g]] + eps)                # [L,H,W] log prob of each level
        if sigma_x > 0:
            lp = np.maximum(lp, -5.0)                      # limit the pull of far-off pixels
            lp = gaussian_filter1d(lp, sigma_x, axis=2, mode="nearest")
        ing = grp == g
        if not ing.any():
            continue
        dp = np.zeros((L, W)); bp = np.zeros((H, L, W), np.int8)
        for y in range(H):
            ig = ing[y]
            if not ig.any():
                continue
            best = np.empty((L, W)); arg = np.zeros((L, W), np.int8)
            best[0] = dp[0]
            run_max, run_arg = dp[0] - beta, np.zeros(W, np.int8)   # best of levels below l, minus switch cost
            for l in range(1, L):
                stay = dp[l] >= run_max
                best[l] = np.where(stay, dp[l], run_max)
                arg[l] = np.where(stay, l, run_arg)
                up = dp[l] - beta > run_max
                run_max = np.where(up, dp[l] - beta, run_max)
                run_arg = np.where(up, l, run_arg).astype(np.int8)
            dp = np.where(ig[None], lp[:, y, :] + best, dp)
            bp[y] = arg
        cur = dp.argmax(0)
        for y in range(H - 1, -1, -1):
            xs = np.where(ing[y])[0]
            if len(xs):
                out[y, xs] = ID_OF[g][cur[xs]]
                cur[xs] = bp[y][cur[xs], xs]
    return out[::-1] if reverse else out