"""Generate capacitance and EWOD force degradation curves (Section V-A, Fig. 6)."""

from __future__ import annotations

import argparse

from drl_meda.evaluation import plot_degradation_physics


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot DMFB capacitance & EWOD force degradation.")
    parser.add_argument("--out", type=str, default="outputs/degradation_physics.png")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    out = plot_degradation_physics(args.out, seed=args.seed)
    print(f"Saved degradation plot to {out}")


if __name__ == "__main__":
    main()
