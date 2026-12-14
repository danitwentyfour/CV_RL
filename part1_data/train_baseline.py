from part1_data._trainer import make_parser, run_ce_training


def main():
    args = make_parser("baseline").parse_args()
    run_ce_training(args, method="ce_baseline", p_bg=0.0)


if __name__ == "__main__":
    main()
