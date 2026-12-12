import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro


@dataclass(frozen=True)
class Args:
    runs: tuple[str, ...]
    out_dir: str = "runs"


def pm(values: list[float], fmt: str = ".3f") -> str:
    return f"{values[0]:{fmt}}" if len(values) == 1 else f"{np.mean(values):{fmt}} ± {np.std(values):{fmt}}"


def allo(d: dict) -> list[float]:
    return [v for k, v in d.items() if k.startswith("allo")]


def main(args: Args) -> None:
    """summarize the results of multiple runs"""
    res = {r: json.loads((Path(args.out_dir) / r / "results.json").read_text()) for r in args.runs}

    print("| run | n train/test | knn + eigsh (s) | ALLO train (s) | subspace train (ALLO) | subspace test (exact ext. / ALLO) | mean cos | eig err |")
    print("|---|---|---|---|---|---|---|---|")
    for r, s in res.items():
        t, f = s["times"], s["final"]
        print(f"| {r} | {s['n_train']}/{s['n_test']} | {t['knn'] + t['exact']:.1f} | {t['allo']:.0f} | "
              f"{pm(allo(s['train_subspace']))} | {s['test_subspace']['exact']:.3f} / {pm(allo(s['test_subspace']))} | "
              f"{np.mean(f['cosine']):.3f} | {np.mean(f['eig_abs_err']):.1e} |")

    print()
    print("| run | method | train ACC | train NMI | train ARI | test ACC | test NMI | test ARI |")
    print("|---|---|---|---|---|---|---|---|")
    for r, s in res.items():
        groups: dict[str, list[dict]] = {}
        for c in s["clustering"]:
            groups.setdefault("allo" if c["method"].startswith("allo") else c["method"], []).append(c)
        for method, cs in groups.items():
            cols = [pm([c[split][m] for c in cs]) for split in ("train", "test") for m in ("acc", "nmi", "ari")]
            print(f"| {r} | {method} | " + " | ".join(cols) + " |")


if __name__ == "__main__":
    main(tyro.cli(Args))
