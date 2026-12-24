"""Data and fit shared by the other scripts.

Everything is handled as a small shift from BIPM's official 2025 value, in parts in 10^18.

BIPM's measurements are read from its own file (StdFreq2026.zip, https://doi.org/10.59161/StdFreq2026).
SHA-256 of the version used: de144b7e49391fff9370fd9730edd16cd16150d8395a5bf78ac070ea5858b089
The 22 newer ratios are typed in below, exactly as their papers print them.
"""
import re
import sys
import zipfile
from decimal import Decimal, getcontext
from pathlib import Path

import numpy as np

getcontext().prec = 50

# BIPM's numbering of the frequencies. 15 is caesium, which defines the second.
ATOMS = {1: "In+", 2: "H", 3: "Hg", 4: "Al+", 5: "Hg+", 6: "Yb+(E2)", 7: "Yb+(E3)", 8: "Yb", 9: "Ca",
         10: "Sr+", 11: "88Sr", 12: "Sr", 13: "Ca+", 14: "Rb"}
NUMBER = {name: number for number, name in ATOMS.items()}
CAESIUM = 15

# The nine measurements in question.
PARIS_2022 = {118, 143, 146, 148, 149, 150, 152}    # clock SYRTE-Sr2, March 2022
BOULDER_2018 = {102, 103}                           # Yb/Sr and Al+/Sr, published 2021
THE_NINE = PARIS_2022 | BOULDER_2018

# BIPM switches these seven off by multiplying their uncertainty by 10,000.
DUPLICATE = {51}
GERMAN_SR3 = {117, 127, 142, 147, 151, 153}
GERMAN_BY_FIBRE = {127, 147, 153}                   # its three precise results
SWITCHED_OFF = DUPLICATE | GERMAN_SR3

# Which clocks made which measurement in the March 2022 campaign: arXiv:2505.06763, Table 2.
# BIPM's file names only the atom, so this has to come from the paper.
CLOCKS_2022 = {
    108: ("PTB-Yb1E2", "PTB-Yb1E3"), 114: ("NPL-E3Yb+3", "NPL-Sr1"), 115: ("NPL-E3Yb+3", "NMIJ-Yb1"),
    116: ("NPL-E3Yb+3", "MIKES-Sr+1"), 118: ("NPL-E3Yb+3", "SYRTE-Sr2"), 119: ("PTB-Yb1E3", "NPL-Sr1"),
    120: ("NMIJ-Yb1", "NPL-Sr1"), 121: ("MIKES-Sr+1", "NPL-Sr1"), 125: ("PTB-In1", "IT-Yb1"),
    126: ("PTB-Yb1E3", "IT-Yb1"), 135: ("PTB-In1", "PTB-Yb1E3"), 140: ("PTB-Yb1E3", "MIKES-Sr+1"),
    141: ("NMIJ-Yb1", "MIKES-Sr+1"), 143: ("MIKES-Sr+1", "SYRTE-Sr2"), 144: ("PTB-Yb1E3", "NMIJ-Yb1"),
    146: ("PTB-In1", "SYRTE-Sr2"), 148: ("PTB-Yb1E3", "SYRTE-Sr2"), 149: ("IT-Yb1", "SYRTE-Sr2"),
    150: ("PTB-Yb1E3", "SYRTE-Sr2"), 152: ("NMIJ-Yb1", "SYRTE-Sr2"),
}

# For the test that puts the German clock back: its partners, and the correlations of its three precise results
# (arXiv:2505.06763, Tables 2 and S3). Pairs the paper leaves blank are taken as 0.
GERMAN_CLOCKS = {127: ("IT-Yb1", "PTB-Sr3"), 147: ("PTB-Yb1E3", "PTB-Sr3"), 153: ("PTB-In1", "PTB-Sr3")}
GERMAN_CORRELATIONS = {(135, 153): .507, (125, 153): .145, (146, 153): .200, (147, 153): .385, (127, 153): .094,
                       (135, 147): -.347, (126, 147): .077, (147, 148): .108, (127, 147): .132,
                       (125, 127): -.865, (126, 127): -.940, (127, 146): -.011, (127, 148): -.012, (127, 149): .691}

# Ratios published after BIPM's cut-off of 30 June 2025:
# label, top atom, bottom atom, value(uncertainty in the last digits), top clock, bottom clock, source.
NEWER = [
    ("A1", "Al+", "Sr", "2.6117014317814627101(58)", "NIST Al+ 2025", "JILA Sr 2025", "arXiv:2512.21428"),
    ("A2", "Al+", "Yb", "2.1628871275166636674(70)", "NIST Al+ 2025", "NIST Yb 2025", "arXiv:2512.21428"),
    ("A3", "Yb", "Sr", "1.2075070393433377230(37)", "NIST Yb 2025", "JILA Sr 2025", "arXiv:2512.21428"),
    ("P1", "Hg", "Yb+(E3)", "1.75757282146831299(10)", "SYRTE Hg 2023", "NPL Yb+ 2023", "arXiv:2604.27963"),
    ("P2", "Hg", "Yb+(E3)", "1.757572821468313043(99)", "SYRTE Hg 2023", "PTB Yb+ 2023", "arXiv:2604.27963"),
    ("P3", "Hg", "Yb", "2.17747319413456473(13)", "SYRTE Hg 2023", "INRIM Yb 2023", "arXiv:2604.27963"),
    ("P4", "Hg", "Sr", "2.62931420989890908(16)", "SYRTE Hg 2023", "NPL Sr 2023", "arXiv:2604.27963"),
    ("P5", "Yb+(E2)", "Yb+(E3)", "1.072007373634205480(29)", "PTB Yb+(E2) 2023", "PTB Yb+ 2023", "arXiv:2604.27963"),
    ("P6", "Yb+(E3)", "Yb+(E3)", "0.9999999999999999929(77)", "NPL Yb+ 2023", "PTB Yb+ 2023", "arXiv:2604.27963"),
    ("P7", "Yb+(E3)", "Yb", "1.238909231832259570(30)", "NPL Yb+ 2023", "INRIM Yb 2023", "arXiv:2604.27963"),
    ("P8", "Yb+(E3)", "Sr", "1.495991618544900563(23)", "NPL Yb+ 2023", "NPL Sr 2023", "arXiv:2604.27963"),
    ("P9", "Yb+(E3)", "Yb", "1.238909231832259569(27)", "PTB Yb+ 2023", "INRIM Yb 2023", "arXiv:2604.27963"),
    ("P10", "Yb+(E3)", "Sr", "1.495991618544900560(22)", "PTB Yb+ 2023", "NPL Sr 2023", "arXiv:2604.27963"),
    ("P11", "Yb", "Sr", "1.207507039343337718(32)", "INRIM Yb 2023", "NPL Sr 2023", "arXiv:2604.27963"),
    ("D", "Al+", "Sr", "2.611701431781462651(36)", "PTB Al+ 2025", "PTB Sr3 early 2025", "arXiv:2606.23151"),
    ("V", "Yb+(E3)", "Sr", "1.4959916185449005881(65)", "PTB Yb+ 2023-25", "PTB Sr4 2023-25", "arXiv:2608.01916"),
    ("H", "Yb", "Sr", "1.2075070393433377168(25)", "Wuhan Yb 2026", "Shanghai Sr 2026", "arXiv:2610.34250"),
    ("K", "Yb+(E3)", "Sr", "1.495991618544900570(15)", "PTB Yb+ 2025", "PTB Sr3 2025", "arXiv:2612.18825"),
    ("F", "Sr+", "Yb+(E3)", "0.6926711632159660405(20)", "PTB Sr+ 2025", "PTB Yb+ 2025b", "arXiv:2603.23446"),
    ("L", "Yb+(E3)", "Yb+(E2)", "0.932829404530965340(39)", "Colorado Yb+ 2026", "Colorado Yb+(E2) 2026", "arXiv:2609.26775"),
    ("W", "Sr+", "Ca+", "1.08207653638189698(2)", "Weizmann Sr+ 2026", "Weizmann Ca+ 2026", "Phys. Rev. Lett. 137, 243401"),
    ("T", "Yb+(E3)", "Yb+(E3)", "1.0000000000000000010(48)", "PTB Yb+ 2026", "NPL Yb+ 2026", "arXiv:2610.29980"),
]
LABELS = [row[0] for row in NEWER]

# A 23rd ratio, printed in a project report but in no paper we know of. Used only as a check, as if independent.
# TOCK project, deliverable D8 (30 April 2026), Table 4:
# https://www.ptb.de/epm2022/fileadmin/epm2022/tock/documents/TOCK_D8.pdf
TURIN = ("G", "Yb", "Sr", "1.207507039343337725(26)", "INRIM Yb 2025", "PTB Sr4 in Turin", "TOCK D8")

# Correlations printed in the papers. A: arXiv:2512.21428, supplement. P: arXiv:2604.27963, Table III.
CORRELATIONS = {("A1", "A2"): .39, ("A1", "A3"): .27, ("A2", "A3"): -.74}
for i, j, c in [(1, 2, 925), (1, 3, 882), (1, 4, 887), (1, 6, -45), (1, 7, -27), (1, 8, -13), (1, 10, 7), (1, 11, 4),
                (2, 3, 864), (2, 4, 883), (2, 5, 5), (2, 6, 38), (2, 9, -22), (2, 10, -20), (3, 4, 814), (3, 7, 322),
                (3, 9, 320), (3, 11, -269), (4, 6, -13), (4, 7, -5), (4, 8, 219), (4, 10, 212), (4, 11, 143),
                (5, 6, 37), (5, 9, -15), (5, 10, -22), (6, 7, 120), (6, 8, 117), (6, 9, -92), (6, 10, -234),
                (6, 11, -29), (7, 8, 28), (7, 9, 867), (7, 10, -18), (7, 11, -750), (8, 10, 866), (8, 11, 506),
                (9, 10, 49), (9, 11, -720), (10, 11, 491)]:
    CORRELATIONS[f"P{i}", f"P{j}"] = c / 1000

# Our own estimate of links the papers don't give: the same clock, or the same method, used in different papers.
# Each line is one shared systematic error (parts in 10^18) and its sign in each ratio.
SHARED_ERRORS = [
    dict(P2=-2.7, P5=-2.7, P6=-2.7, P9=2.7, P10=2.7, V=2.7, K=2.7, F=-2.7, T=2.7),    # PTB Yb+(E3)
    dict(P1=-2.2, P6=2.2, P7=2.2, P8=2.2, T=-1.8),                                    # NPL Yb+(E3)
]
SR3_SHARED = 8.9**2 + 3.7**2                                                          # PTB Sr3 in D and K

# Used only as a check: systematic errors of clocks that took part in both the 2022 and the 2023 campaign.
BOTH_CAMPAIGNS = {"PTB-Yb1E3 2022": ("PTB Yb+ 2023", 2.7), "NPL-E3Yb+3 2022": ("NPL Yb+ 2023", 2.2),
                  "NPL-Sr1 2022": ("NPL Sr 2023", 14), "IT-Yb1 2022": ("INRIM Yb 2023", 20)}


def read_bipm(path):
    """Return BIPM's measurements, their correlations and the official values."""
    archive = zipfile.ZipFile(path)

    def lines(start):
        name = next(n for n in archive.namelist() if Path(n).name.startswith(start) and "__MACOSX" not in n)
        return archive.read(name).decode("latin-1").splitlines()

    measurements, correlations, section = {}, {}, None
    for line in lines("ClockInput"):
        words = line.split()
        if not words:
            continue
        if words[0] in ("N", "NCorrCoeffs"):
            section = words[0]
        elif section == "N" and re.fullmatch(r"q\d+", words[0]):
            top, bottom = re.fullmatch(r"nu(\d+)(?:_over_nu(\d+))?", words[1]).groups()
            paper = re.match(r"\[([A-Za-z]+\d{4}[ab]?|[^\],]+)", words[4])[1]
            measurements[int(words[0][1:])] = (int(top), int(bottom or CAESIUM), Decimal(words[2]), Decimal(words[3]), paper)
        elif section == "NCorrCoeffs":
            p, q = re.match(r"r\(q(\d+),q(\d+)\)", words[0]).groups()
            correlations[int(p), int(q)] = float(words[1])

    official = {CAESIUM: Decimal(9192631770)}
    for line in lines("ClockOutputData"):
        found = re.match(r"nu(\d+)\s+([\d.]+) Hz \+/-", line)
        if found:
            official[int(found[1])] = Decimal(found[2])
    return measurements, correlations, official


class Data:
    """A set of measurements: shifts y, covariance V, and which atoms each one compares (design matrix A)."""

    def __init__(self, path, newer=True, restore=(), extra=(), link_campaigns=False):
        measurements, correlations, official = read_bipm(path)
        self.official = official
        ids = [q for q in measurements if q not in SWITCHED_OFF or q in restore]
        rows, shifts, errors, self.clocks = [], [], [], []
        for q in ids:
            top, bottom, value, error, paper = measurements[q]
            if q in restore:
                error /= 10000
            rows.append(self.row(top, bottom))
            shifts.append(self.shift(top, bottom, value))
            errors.append(float(error / value * 10**18))
            pair = CLOCKS_2022.get(q) or GERMAN_CLOCKS.get(q)
            if pair:
                self.clocks.append(tuple(f"{clock} 2022" for clock in pair))
            else:
                self.clocks.append(tuple(None if atom == CAESIUM else f"{ATOMS[atom]} in {paper}" for atom in (top, bottom)))
        labels = list(ids)
        if newer:
            for label, top, bottom, printed, top_clock, bottom_clock, _ in NEWER + list(extra):
                value, error = parse(printed)
                rows.append(self.row(NUMBER[top], NUMBER[bottom]))
                shifts.append(self.shift(NUMBER[top], NUMBER[bottom], value))
                errors.append(float(error / value * 10**18))
                self.clocks.append((top_clock, bottom_clock))
                labels.append(label)
        self.labels, self.A = labels, np.array(rows)
        self.y, self.u = np.array(shifts), np.array(errors)

        R = np.eye(len(labels))
        place = {label: i for i, label in enumerate(labels)}
        for (p, q), r in {**correlations, **(CORRELATIONS if newer else {}), **(GERMAN_CORRELATIONS if restore else {})}.items():
            if p in place and q in place:
                R[place[p], place[q]] = R[place[q], place[p]] = r
        self.V = R * np.outer(self.u, self.u)
        if newer:
            for shared in SHARED_ERRORS:
                for p, a in shared.items():
                    for q, b in shared.items():
                        if p[0] != q[0]:                       # within a paper its own correlations already cover this
                            self.V[place[p], place[q]] += a * b
            for p, q in (("D", "K"), ("K", "D")):
                self.V[place[p], place[q]] += SR3_SHARED
        if link_campaigns:
            for old, (new, size) in BOTH_CAMPAIGNS.items():
                sign = {clock: np.array([(pair[0] == clock) - (pair[1] == clock) for pair in self.clocks]) for clock in (old, new)}
                shared = size**2 * np.outer(sign[old], sign[new])
                self.V += shared + shared.T
        if np.linalg.eigvalsh(self.V / np.sqrt(np.outer(np.diag(self.V), np.diag(self.V)))).min() <= 0:
            raise ValueError("these correlations can't all be true at once")

    def row(self, top, bottom):
        row = np.zeros(14)
        row[top - 1] += 1
        if bottom != CAESIUM:
            row[bottom - 1] -= 1
        return row

    def shift(self, top, bottom, value):
        reference = self.official[top] if bottom == CAESIUM else self.official[top] / self.official[bottom]
        return float((value / reference - 1) * 10**18)

    def without(self, labels):
        """Which rows remain when these measurements are left out."""
        return np.array([i for i, label in enumerate(self.labels) if label not in labels])

    def pattern(self, labels, atom="Sr"):
        """How one shift of this atom's clock would show up in each of these measurements."""
        return np.where([label in labels for label in self.labels], self.A[:, NUMBER[atom] - 1], 0.0)

    def clock_runs(self):
        """One entry for every clock in the 2022 campaign and in the newer papers, and one for every atom in every other
        paper, with the pattern that a rise of that clock's frequency would leave. Two clocks that only ever appear in
        one shared result can't be told apart: they are listed together, and the sign is that of the first."""
        patterns = {}
        for i, (top, bottom) in enumerate(self.clocks):
            for clock, sign in ((top, 1.0), (bottom, -1.0)):
                if clock:
                    patterns.setdefault(clock, np.zeros(len(self.labels)))[i] += sign
        runs = {}
        for clock, pattern in patterns.items():
            if not pattern.any():
                continue
            key = tuple(-pattern) if tuple(-pattern) in runs else tuple(pattern)
            runs.setdefault(key, []).append(clock)
        return {" or ".join(names): np.array(pattern) for pattern, names in runs.items()}


def parse(printed):
    """'1.234(56)' -> value and uncertainty"""
    digits, error = printed.rstrip(")").split("(")
    value = Decimal(digits)
    return value, Decimal(error).scaleb(value.as_tuple().exponent)


def fit(A, y, V, noise=0.0):
    """Least squares with correlations. Returns the values, their covariance and the misfit (chi-squared)."""
    W = np.linalg.inv(V + noise**2 * np.eye(len(y)))
    covariance = np.linalg.pinv(A.T @ W @ A)
    x = covariance @ A.T @ W @ y
    residual = y - A @ x
    return x, covariance, residual @ W @ residual


def noise_needed(A, y, V):
    """BIPM's recipe: the equal extra noise that brings the misfit down to what is expected."""
    expected = len(y) - A.shape[1]
    if fit(A, y, V)[2] <= expected:
        return 0.0
    low, high = 0.0, 500.0
    for _ in range(50):
        middle = (low + high) / 2
        low, high = (middle, high) if fit(A, y, V, middle)[2] > expected else (low, middle)
    return high


def ratio(top, bottom):
    row = np.zeros(14)
    row[NUMBER[top] - 1] += 1
    row[NUMBER[bottom] - 1] -= 1
    return row


def path_from_command_line():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("StdFreq2026.zip")
    if not path.exists():
        sys.exit(f"BIPM's data file isn't at {path}.\nGet StdFreq2026.zip from https://doi.org/10.59161/StdFreq2026 "
                 f"and put it next to these scripts, or give its path:\n   python {Path(sys.argv[0]).name} path/to/StdFreq2026.zip")
    return path
