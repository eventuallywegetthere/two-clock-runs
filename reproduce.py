"""Prints every number in the technical note that comes from the least-squares fit.

    python reproduce.py path/to/StdFreq2026.zip        (needs numpy, takes a few seconds)

Shifts, uncertainties and noise are in parts in 10^18. "The nine" are the seven measurements made with the Paris
strontium clock in March 2022 and the two made with the Boulder strontium clock in 2018.
"""
import csv
from itertools import combinations
from pathlib import Path

import numpy as np

from clocks import (BOULDER_2018, CLOCKS_2022, GERMAN_BY_FIBRE, LABELS, NUMBER, PARIS_2022, THE_NINE, TURIN, Data, fit, noise_needed,
                    path_from_command_line, ratio)

FACTOR = 2.35                                        # BIPM multiplies its final uncertainties by this
RATIOS = [("Yb+(E3)", "Sr"), ("Yb", "Sr"), ("Al+", "Sr")]
NEWER_RATIOS = set(LABELS)


def heading(text):
    print(f"\n{text}\n{'-' * len(text)}")


def part(data, rows, extra=0.0):
    V = data.V + extra
    return data.A[rows], data.y[rows], V[np.ix_(rows, rows)]


def shared_error(data, size):
    """The repair: allow each of the two clock runs one unknown shift of this typical size. Nothing is removed."""
    paris, boulder = data.pattern(PARIS_2022), data.pattern(BOULDER_2018)
    return size**2 * (np.outer(paris, paris) + np.outer(boulder, boulder))


def values(A, y, V):
    noise = noise_needed(A, y, V)
    x, covariance, _ = fit(A, y, V, noise)
    cells = []
    for top, bottom in RATIOS:
        r = ratio(top, bottom)
        cells.append((r @ x, FACTOR * (r @ covariance @ r) ** 0.5))
    return noise, cells


def show(name, result):
    noise, cells = result
    print(f"{name:52s}{noise:6.1f}   " + "   ".join(f"{value:+7.1f} +- {error:4.1f}" for value, error in cells))


def misfit(data, left_out=()):
    rows = data.without(left_out)
    return fit(*part(data, rows))[2], len(rows) - 14


def excess(data, name):
    before, expected_before = misfit(data)
    after, expected_after = misfit(data, THE_NINE)
    removed = 1 - (after - expected_after) / (before - expected_before)
    print(f"{name:32s}{before:7.1f} ({expected_before})   without the nine {after:6.1f} ({expected_after})   "
          f"excess removed {removed:.1%}")


def main():
    path = path_from_command_line()
    bipm, both = Data(path, newer=False), Data(path)
    everything, kept = both.without(()), both.without(THE_NINE)

    heading("1. Does this reproduce BIPM's own result?")
    x, _, _ = fit(bipm.A, bipm.y, bipm.V, noise_needed(bipm.A, bipm.y, bipm.V))
    print(f"{len(bipm.y)} measurements; extra noise {noise_needed(bipm.A, bipm.y, bipm.V):.2f} (BIPM: 53.24); "
          f"largest difference from the 14 official values {abs(x).max():.4f}")

    heading("2. Misfit (chi-squared) with no noise added, and in brackets what is expected")
    excess(bipm, "BIPM's 146 measurements")
    excess(both, "with the 22 newer ratios")

    turin = {q for q, pair in CLOCKS_2022.items() if "IT-Yb1" in pair}
    print("Excess removed, and the noise still needed, when other groups are left out:")
    for name, group in (("Paris 2022 only", PARIS_2022), ("Boulder Sr 2018 only", BOULDER_2018), ("Paris + Boulder Sr (the nine)", THE_NINE),
                        ("Paris + Turin Yb 2022", PARIS_2022 | turin)):
        cells = []
        for data in (bipm, both):
            (before, expected_before), (after, expected_after) = misfit(data), misfit(data, group)
            removed = 1 - (after - expected_after) / (before - expected_before)
            cells.append(f"{removed:6.1%}, noise {noise_needed(*part(data, data.without(group))):4.1f}")
        print(f"   {name:32s}BIPM's data {cells[0]}      with the newer ratios {cells[1]}")

    heading("3. The next calculation: noise needed, then the shift from the 2025 value and the stated uncertainty")
    print(f"{'':52s}{'noise':>6s}   " + "   ".join(f"{top + '/' + bottom:>15s}" for top, bottom in RATIOS))
    show("2025 list", values(*part(bipm, bipm.without(()))))
    show("2025 list without the nine", values(*part(bipm, bipm.without(THE_NINE))))
    paris = 100**2 * np.outer(bipm.pattern(PARIS_2022), bipm.pattern(PARIS_2022))
    show("2025 list, shared error of 100 for Paris only", values(*part(bipm, bipm.without(()), paris)))
    show("newer ratios added, same recipe", values(*part(both, everything)))
    show("newer ratios added, without the nine", values(*part(both, kept)))
    for size in (50, 100, 200):
        show(f"newer ratios added, shared error of {size}", values(*part(both, everything, shared_error(both, size))))
    for name, rows in (("with", everything), ("without", kept)):
        A, y, V = part(both, rows)
        covariance = fit(A, y, V, noise_needed(A, y, V))[1]
        others = ", ".join(f"{top}/{bottom} {FACTOR * (ratio(top, bottom) @ covariance @ ratio(top, bottom)) ** 0.5:.0f}"
                           for top, bottom in RATIOS + [("Al+", "Yb"), ("Yb+(E3)", "Yb"), ("Sr+", "Yb+(E3)"), ("In+", "Sr"), ("Hg", "Sr")])
        print(f"   stated uncertainty {name:8s}the nine: Sr against caesium {FACTOR * covariance[NUMBER['Sr'] - 1, NUMBER['Sr'] - 1] ** 0.5:.0f}; {others}")

    x, covariance, _ = fit(bipm.A, bipm.y, bipm.V, noise_needed(bipm.A, bipm.y, bipm.V))
    new = both.without(set(bipm.labels))
    stated = FACTOR**2 * np.einsum("ij,jk,ik->i", both.A[new], covariance, both.A[new])
    apart = abs(both.y[new] - both.A[new] @ x) / np.sqrt(stated + both.u[new] ** 2)
    print(f"The {len(new)} newer ratios against the 2025 values: at most {apart.max():.2f} combined uncertainties apart")

    heading("4. The same with other choices of newer ratios (same recipe, then without the nine)")
    choices = {
        "without the Boulder 2025 paper": {"A1", "A2", "A3"},
        "without Wuhan-Shanghai": {"H"},
        "without the PTB transportable clock": {"V"},
        "without the 2023 European campaign": {f"P{i}" for i in range(1, 12)},
        "without D, K, L, W and T": set("DKLWT"),
        "only the most precise: A1-A3, V, H, F": NEWER_RATIOS - {"A1", "A2", "A3", "V", "H", "F"},
    }
    for name, dropped in choices.items():
        show(name, values(*part(both, both.without(dropped))))
        show("", values(*part(both, both.without(dropped | THE_NINE))))
    linked = Data(path, link_campaigns=True)
    show("2022 and 2023 campaigns linked by shared clocks", values(*part(linked, linked.without(()))))
    show("", values(*part(linked, linked.without(THE_NINE))))
    report = Data(path, extra=[TURIN])
    show("plus Turin Yb / PTB Sr4 (a project report)", values(*part(report, report.without(()))))
    show("", values(*part(report, report.without(THE_NINE))))
    print(f"   that ratio on its own: {report.y[-1]:+.0f} +- {report.u[-1]:.0f} from the 2025 value")
    larger = both.V * 1.05**2
    print(f"If every stated error bar were 5% larger: noise {noise_needed(both.A, both.y, larger):.1f} with the nine, "
          f"{noise_needed(both.A[kept], both.y[kept], larger[np.ix_(kept, kept)]):.1f} without")

    heading("5. Direct comparisons with strontium-87 that claim an error bar under 50, against the fit with a shared error of 100")
    A, y, V = part(both, everything, shared_error(both, 100))
    x = fit(A, y, V, noise_needed(A, y, V))[0]
    inside = []
    for i, label in enumerate(both.labels):
        against_caesium = both.A[i].sum() != 0
        if both.A[i, NUMBER["Sr"] - 1] == 0 or against_caesium or both.u[i] >= 50:
            continue
        off = -both.A[i, NUMBER["Sr"] - 1] * (both.y[i] - both.A[i] @ x)
        bars = abs(off) / both.u[i]
        name = f"q{label}" if isinstance(label, int) else label
        print(f"{name:5s} {' / '.join(c or '-' for c in both.clocks[i]):48s} off by {off:+7.1f} +- {both.u[i]:4.1f} = {bars:4.1f} error bars"
              + ("   <- one of the nine" if label in THE_NINE else ""))
        if label not in THE_NINE:
            inside.append(bars)
    print(f"{len(inside)} comparisons that aren't among the nine; the furthest off is {max(inside):.1f} error bars")

    heading("6. Letting any clock run have one unknown shift: how far does the misfit fall?")
    print("(clock runs with no other link to the rest can't be tested and are skipped)")
    for data, name in ((bipm, "BIPM's 146 measurements"), (both, "with the 22 newer ratios")):
        search(data, name)

    heading("7. A test with a known answer: the three precise results of the German clock BIPM left out (PTB Sr3, 2022) are put back")
    stepwise(Data(path, restore=GERMAN_BY_FIBRE), "with the 22 newer ratios")
    stepwise(Data(path, newer=False, restore=GERMAN_BY_FIBRE), "BIPM's measurements only")

    heading("8. The Paris clock day by day, 28 February to 1 April 2022 (read off Fig. S1 of arXiv:2505.06763)")
    daily()


def daily():
    """How slow the clocks looked. The two CSV files are read off Fig. S1 of arXiv:2505.06763, good to a few parts in 10^18.

    paris_daily.csv: two strontium clocks against the German ytterbium ion clock. The figure plots differences from 2021
    reference values; 17 is subtracted to put zero where the newer ratios put a good strontium clock.
    paris_partners.csv: the Paris clock against each of its four partner clocks, as plotted.
    """
    with open(Path(__file__).with_name("paris_daily.csv")) as file:
        days = [row for row in csv.DictReader(file)]
    for name in ("Paris strontium clock", "German strontium clock"):
        slow = [float(day[name]) for day in days if day[name]]
        print(f"{name:24s}{len(slow)} days, slow by {min(slow):.0f} to {max(slow):.0f}, a range of {max(slow) - min(slow):.0f}")
    with open(Path(__file__).with_name("paris_partners.csv")) as file:
        days = [row for row in csv.DictReader(file)]
    print("The rise from 3-6 March to 7-10 March, as seen by each partner clock:")
    for name in list(days[0])[1:]:
        before = [float(day[name]) for day in days if day[name] and "2022-03-03" <= day["day"] <= "2022-03-06"]
        after = [float(day[name]) for day in days if day[name] and "2022-03-07" <= day["day"] <= "2022-03-10"]
        print(f"   {name:28s}{np.mean(after) - np.mean(before):+5.0f}")


def gains(data, W, runs):
    """Fall in misfit when these runs are each given a free shift (exact, by linear algebra on the fitted residuals)."""
    H = data.A.T @ W @ data.A
    P = W - W @ data.A @ np.linalg.pinv(H) @ data.A.T @ W
    E = np.column_stack([data.clock_runs()[run] for run in runs])
    return E.T @ P @ E, E.T @ P @ data.y


def search(data, name):
    W = np.linalg.inv(data.V)
    runs = list(data.clock_runs())
    Q, b = gains(data, W, runs)
    usable = [i for i in range(len(runs)) if Q[i, i] > 1e-8]            # a clock with a single link to the rest has no say
    start = fit(data.A, data.y, data.V)[2]
    single = sorted(((b[i] ** 2 / Q[i, i], runs[i]) for i in usable), reverse=True)
    pairs = []
    for i, j in combinations(usable, 2):
        q = Q[np.ix_([i, j], [i, j])]
        if np.linalg.det(q) > 1e-6 * q[0, 0] * q[1, 1]:
            pairs.append((b[[i, j]] @ np.linalg.solve(q, b[[i, j]]), runs[i], runs[j]))
    pairs.sort(reverse=True)
    print(f"{name}: misfit {start:.1f}; {len(usable)} clock runs, {len(pairs)} pairs")
    for gain, run in single[:4]:
        print(f"   one shift    -{gain:5.1f} -> {start - gain:5.1f}   {run}")
    for gain, first, second in pairs[:6]:
        print(f"   two shifts   -{gain:5.1f} -> {start - gain:5.1f}   {first} + {second}")


def stepwise(data, name):
    """Add one free shift at a time, always the one that helps most."""
    W = np.linalg.inv(data.V)
    runs = list(data.clock_runs())
    Q, b = gains(data, W, runs)
    misfit_now, chosen = fit(data.A, data.y, data.V)[2], []
    start = misfit_now
    print(f"{name}: {len(data.y)} measurements, misfit {start:.1f}, expected {len(data.y) - 14}")
    for _ in range(5):
        best = None
        for i in range(len(runs)):
            if i in chosen or Q[i, i] < 1e-8:
                continue
            k = chosen + [i]
            q = Q[np.ix_(k, k)]
            if np.linalg.cond(q) < 1e10:
                shift = np.linalg.solve(q, b[k])
                gain = b[k] @ shift
                if best is None or gain > best[0]:
                    best = gain, i, shift, np.linalg.inv(q)
        gain, i, shift, covariance = best
        chosen.append(i)
        print(f"   {len(chosen)}. {runs[i]:44s} misfit {misfit_now:6.1f} -> {start - gain:6.1f}   shift {shift[-1]:+7.1f} +- {covariance[-1, -1]**0.5:.1f}")
        misfit_now = start - gain


if __name__ == "__main__":
    main()
