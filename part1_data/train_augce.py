from part1_data._trainer import make_parser, run_ce_training


def main():
    ap = make_parser("augce")
    ap.add_argument("--p-bg", type=float, default=0.7)
    args = ap.parse_args()
    run_ce_training(args, method="ce_bg_aug", p_bg=args.p_bg)


if __name__ == "__main__":
    main()
