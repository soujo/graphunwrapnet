from __future__ import annotations

import argparse

from .config import Config
from .pipeline import run_all_lambdas


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Modulo EEG pipeline.")
    defaults = Config()
    parser.add_argument("--data-dir", default=defaults.data_dir)
    parser.add_argument("--run-root", default=defaults.run_root)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--num-workers", type=int, default=defaults.num_workers)
    parser.add_argument("--prefetch-factor", type=int, default=defaults.prefetch_factor)
    parser.add_argument("--k-knn", type=int, default=defaults.k_knn)
    parser.add_argument("--k-jump", type=int, default=defaults.K_jump)
    parser.add_argument("--seg-len", type=int, default=defaults.seg_len)
    parser.add_argument("--n-ch", type=int, default=defaults.n_ch)
    parser.add_argument("--lambdas", default=",".join(str(x) for x in defaults.lambdas))
    parser.add_argument("--select-by", choices=["acc_z", "loss"], default=defaults.select_by)
    parser.add_argument("--save-test-preds", action="store_true", default=defaults.save_test_preds)
    parser.add_argument("--no-save-test-preds", action="store_false", dest="save_test_preds")
    parser.add_argument("--save-epoch-metrics", action="store_true", default=defaults.save_epoch_metrics)
    parser.add_argument("--no-save-epoch-metrics", action="store_false", dest="save_epoch_metrics")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> Config:
    lambdas = tuple(float(x.strip()) for x in args.lambdas.split(",") if x.strip())
    return Config(
        data_dir=args.data_dir,
        run_root=args.run_root,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        k_knn=args.k_knn,
        K_jump=args.k_jump,
        seg_len=args.seg_len,
        n_ch=args.n_ch,
        lambdas=lambdas,
        select_by=args.select_by,
        save_test_preds=args.save_test_preds,
        save_epoch_metrics=args.save_epoch_metrics,
    )


def main() -> None:
    args = parse_args()
    cfg = build_config(args)
    run_all_lambdas(cfg)


if __name__ == "__main__":
    main()
