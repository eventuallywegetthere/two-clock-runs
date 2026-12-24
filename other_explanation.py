"""Could it be that BIPM's list is less reliable throughout, and no clock run is special? (Section 6 of the note.)

    python other_explanation.py path/to/StdFreq2026.zip        (needs numpy, takes less than a minute)

If every clock run in the list were off, the rest of the list should still disagree once the two worst runs are left out.
This simulates measurements in which every run is off and treats them the way sections 2 and 3 treat the real ones: find
the two runs whose errors would explain the most, leave out their measurements, and see how much noise is still needed.
The errors follow a normal distribution, and then one where large errors are more common (Student's t with 3 degrees of
freedom). Their typical size (standard deviation) is what it takes to explain the total disagreement. Clock runs that appear only in the newer ratios are left as they are. Sizes are in parts in 10^18.
"""
import numpy as np

from clocks import LABELS, Data, fit, noise_needed, path_from_command_line, ratio

SIMULATIONS = 5000
FACTOR = 2.35                                                     # BIPM's safety factor
RATIOS = {"Yb+(E3)/Sr": ("Yb+(E3)", "Sr"), "Yb/Sr": ("Yb", "Sr"), "Al+/Sr": ("Al+", "Sr")}


class Test:
    def __init__(self, data):
        self.data, self.expected = data, len(data.y) - 14
        A, W = data.A, np.linalg.inv(data.V)
        self.P = W - W @ A @ np.linalg.inv(A.T @ W @ A) @ A.T @ W           # y @ P @ y is the misfit of measurements y
        runs = data.clock_runs()
        self.names, self.patterns = list(runs), np.column_stack(list(runs.values()))
        self.Q = self.patterns.T @ self.P @ self.patterns
        q = np.diag(self.Q)
        self.area = np.outer(q, q) - self.Q**2
        self.usable = (self.area > 1e-6 * np.outer(q, q)) & (np.minimum.outer(q, q) > 1e-8)

        # One column for every clock that made a measurement in BIPM's list. "A or B" stands for two clocks.
        from_bipm = ~np.isin(np.array(data.labels, dtype=object), LABELS)
        each = [i for i, name in enumerate(self.names) for _ in name.split(" or ")]
        self.listed = [i for i in each if np.any(self.patterns[from_bipm, i] != 0)]
        self.E = self.patterns[:, self.listed]
        excess = data.y @ self.P @ data.y - self.expected
        self.size = (excess / np.trace(self.E.T @ self.P @ self.E))**.5

    def two_worst_runs(self, y):
        """The two clock runs whose errors would explain the most of the misfit."""
        b, q = self.patterns.T @ self.P @ y, np.diag(self.Q)
        gain = np.outer(b**2, q) + np.outer(q, b**2) - 2 * np.outer(b, b) * self.Q
        gain = np.where(self.usable, gain / np.where(self.usable, self.area, 1), -1)
        return np.unravel_index(gain.argmax(), gain.shape)

    def without(self, pair, y):
        rows = np.flatnonzero(np.all(self.patterns[:, pair] == 0, axis=1))
        return self.data.A[rows], y[rows], self.data.V[np.ix_(rows, rows)]

    def run(self, title):
        data = self.data
        pair = self.two_worst_runs(data.y)
        real = noise_needed(*self.without(pair, data.y))
        noises = self.simulate(lambda rng, runs: rng.normal(size=runs))
        heavier = self.simulate(lambda rng, runs: rng.standard_t(3, size=runs) / 3**.5)        # same standard deviation
        print(f"{title}\n   the two worst runs are {' and '.join(self.names[i] for i in pair)}; without them the noise needed is {real:.1f}")
        print(f"   if all {len(self.listed)} clock runs in BIPM's list were off, typically by {self.size:.0f}, it would typically be "
              f"{np.median(noises):.0f},\n   and as low as {real:.1f} in {np.mean(noises <= real):.1%} of {SIMULATIONS} simulations")
        print(f"   if large errors are more common, it would typically be {np.median(heavier):.0f}, and as low as {real:.1f} in {np.mean(heavier <= real):.1%}")

    def simulate(self, draw):
        """The noise still needed without the two worst runs, in simulated measurements. draw: the errors of the clock runs."""
        rng = np.random.default_rng(1)                               # fixed seed; a last digit may still differ elsewhere
        L, noises = np.linalg.cholesky(self.data.V), []
        for _ in range(SIMULATIONS):
            y = L @ rng.normal(size=len(self.data.y)) + self.size * self.E @ draw(rng, self.E.shape[1])
            noises.append(self.noise(*self.without(self.two_worst_runs(y), y)))
        return np.array(noises)

    @staticmethod
    def noise(A, y, V):
        """The same as noise_needed, but quicker: once the frequencies are taken out, extra noise only shifts the eigenvalues."""
        N = np.linalg.qr(A, mode="complete")[0][:, 14:]
        size, axes = np.linalg.eigh(N.T @ V @ N)
        z2 = (axes.T @ N.T @ y)**2
        low, high = 0.0, 500.0
        if (z2 / size).sum() <= len(z2):
            return 0.0
        while high - low > .01:
            middle = (low + high) / 2
            low, high = (middle, high) if (z2 / (size + middle**2)).sum() > len(z2) else (low, middle)
        return high


def main():
    path = path_from_command_line()
    everything = Test(Data(path))
    everything.run("With the newer ratios added")
    print()
    Test(Data(path, newer=False)).run("BIPM's data alone")

    # What the results would be if every clock run in the list is off.
    data, E, size = everything.data, everything.E, everything.size
    V = data.V + size**2 * E @ E.T
    x, covariance, _ = fit(data.A, data.y, V)
    print("\nIf every clock run in BIPM's list is off, with the newer ratios added")
    for name, pair in RATIOS.items():
        r = ratio(*pair)
        print(f"   {name:12s} {r @ x:+5.0f} +- {FACTOR * (r @ covariance @ r)**.5:.0f} from the 2025 value")
    off = size**2 * E.T @ np.linalg.solve(V, data.y - data.A @ x)
    order = np.argsort(-abs(off))[:4]
    print("   furthest off: " + ", ".join(f"{everything.names[everything.listed[i]]} {off[i]:+.0f}" for i in order))


if __name__ == "__main__":
    main()
