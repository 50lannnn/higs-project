"""Check the pre-registered hypotheses H1-H8 of results/partC_fdg/PLAN.md.

    python scripts/partC_fdg_hypotheses.py SCORES/test SCORES/look_test results/partC_fdg/test_hypotheses.csv

Paired bootstrap over prompts. For "same push" / "same saturation" comparisons the plain cfg*+higs
runs are interpolated at the method's mean w_eff / saturation; the interpolation is redone inside
every resample, so its uncertainty is part of the CI.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from partC_fdg_analyze import is_plain, load  # noqa: E402

N_BOOT = 5000
ROWS: list[dict] = []


class Data:
    def __init__(self, runs, look):
        self.runs, self.look = runs, look
        self.n = len(runs["higs"])
        rng = np.random.default_rng(0)
        # first resample = the data itself, so stat[0] is the point estimate
        self.idx = np.vstack([np.arange(self.n), rng.integers(0, self.n, size=(N_BOOT, self.n))])
        self.cache = {}

    def mean(self, run, k):
        """Mean of metric k in every resample."""
        if (run, k) not in self.cache:
            r = (self.look if "_of__" in run else self.runs)[run]
            assert len(r) == self.n and not r[k].isna().any(), (run, k, len(r))
            self.cache[run, k] = r[k].to_numpy()[self.idx].mean(1)
        return self.cache[run, k]

    def vs_plain(self, run, k, axis):
        """run minus plain cfg*+higs at the same mean value of ``axis``; None if out of range."""
        plain = sorted((p for p in self.runs if is_plain(p)), key=lambda p: self.mean(p, axis)[0])
        x, px = self.mean(run, axis), np.stack([self.mean(p, axis) for p in plain])
        py = np.stack([self.mean(p, k) for p in plain])
        if not px[0, 0] <= x[0] <= px[-1, 0]:
            return None
        ref = np.array([np.interp(x[b], px[:, b], py[:, b]) for b in range(len(x))])
        return self.mean(run, k) - ref


def report(h, what, stat, level=95.0):
    """Record one comparison; returns (low, high)."""
    if stat is None:
        ROWS.append({"hypothesis": h, "comparison": what, "diff": None, "low": None, "high": None, "ci": level})
        return float("nan"), float("nan")
    a = (100 - level) / 2
    lo, hi = np.percentile(stat[1:], [a, 100 - a])
    ROWS.append({"hypothesis": h, "comparison": what, "diff": round(stat[0], 4), "low": round(lo, 4),
                 "high": round(hi, 4), "ci": level})
    return lo, hi


def main():
    runs, look = load(Path(sys.argv[1])), load(Path(sys.argv[2]))
    D = Data(runs, look)
    verdict = {}

    def diff(h, a, b, k):
        return report(h, f"{a} - {b} [{k}]", D.mean(a, k) - D.mean(b, k))

    def check(h, needs, f):
        missing = [r for r in needs if r not in runs and r not in look]
        verdict[h] = f"not run: {missing}" if missing else f()

    F = "fdg5-10+higs"
    check("H1", [F], lambda: diff("H1", F, "higs", "hps")[0] > 0 and diff("H1", F, "higs", "ir")[1] >= 0)
    check("H2", [F], lambda: report("H2", f"{F} - plain at same push [hps]", D.vs_plain(F, "hps", "w_eff"))[0] > 0)

    def h3():
        low = diff("H3", "higs", "cfg2.5", "ir")
        hi_ir, hi_hps = diff("H3", "cfg7.5+higs", "cfg7.5", "ir"), diff("H3", "cfg7.5+higs", "cfg7.5", "hps")
        diff("H3", "higs", "cfg2.5", "hps")
        for k in ("ir", "hps"):  # "CI includes 0" alone does not show that the two gains differ
            g = [D.mean(a, k) - D.mean(b, k) for a, b in (("higs", "cfg2.5"), ("cfg7.5+higs", "cfg7.5"))]
            report("H3", f"HiGS gain at cfg2.5 minus gain at cfg7.5 [{k}]", g[0] - g[1])
        return low[0] > 0 and hi_ir[0] <= 0 <= hi_ir[1] and hi_hps[0] > 0

    check("H3", ["cfg2.5", "cfg7.5", "cfg7.5+higs"], h3)
    check("H4", ["cfg7.5"], lambda: all([diff("H4", "cfg7.5", "higs", k)[0] > 0 for k in ("hps", "ir")]))

    def h5():
        a, b = "fdg2.5-7.5+higs", "cfg3.5+higs"
        hps, sat = diff("H5", a, b, "hps"), diff("H5", a, b, "sat")
        diff("H5", a, b, "ir")
        return hps[0] <= 0 <= hps[1] and sat[1] < 0

    check("H5", ["fdg2.5-7.5+higs", "cfg3.5+higs"], h5)

    def h6(m):
        ok = True
        for axis in ("w_eff", "sat"):
            what = f"{m} - plain at same {axis}"
            ok &= report("H6", what + " [hps]", D.vs_plain(m, "hps", axis), 100 - 5 / 3)[0] > 0
            ok &= report("H6", what + " [ir]", D.vs_plain(m, "ir", axis))[1] >= 0
        return bool(ok)

    for m in ("fdg10-5+higs", "fdg7.5-2.5+higs", "fdg7.5c5-5+higs"):
        check(f"H6 {m}", [m], lambda: h6(m))

    def h7():
        ok = True
        for a, b in (("cfg2.5", "higs"), ("cfg7.5", "cfg7.5+higs")):
            for k in ("hps", "ir"):
                gain = D.mean(b, k) - D.mean(a, k)
                part = D.mean(f"{a}__all_of__{b}", k) - D.mean(a, k)
                report("H7", f"{a} retouched to look like {b}, gain [{k}]", part)
                if k == "hps":
                    ok &= report("H7", f"share of the HiGS gain {a} -> {b} [{k}]", part / gain)[0] > 1 / 3
        for kind in ("sat", "contrast", "sharp"):
            if (name := f"cfg2.5__{kind}_of__higs") in look:
                report("H7", f"share from {kind} alone, cfg2.5 -> higs [hps]",
                       (D.mean(name, "hps") - D.mean("cfg2.5", "hps")) / (D.mean("higs", "hps") - D.mean("cfg2.5", "hps")))
        return bool(ok)

    check("H7", ["cfg2.5", "cfg7.5", "cfg7.5+higs", "cfg2.5__all_of__higs", "cfg7.5__all_of__cfg7.5+higs"], h7)

    def h8():
        a, b = "cfg5+higs+perp", "cfg5+higs+par"
        hps, ir = diff("H8", a, b, "hps"), diff("H8", a, b, "ir")
        return hps[0] > 0 and ir[1] < 0

    check("H8", ["cfg5+higs+perp", "cfg5+higs+par"], h8)

    t = pd.DataFrame(ROWS)
    t.to_csv(sys.argv[3], index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 90):
        print(t.to_string(index=False))
    print(f"\nn = {D.n}")
    for h, v in verdict.items():
        print(h, v if isinstance(v, str) else ("PASS" if v else "FAIL"))


if __name__ == "__main__":
    main()
