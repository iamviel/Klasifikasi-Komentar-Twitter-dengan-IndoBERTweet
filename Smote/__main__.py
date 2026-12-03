"""Perintah lokal untuk persiapan, training, rekap, dan evaluasi SMOTE."""

import argparse
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Siapkan pasangan sintetis train.")
    train = commands.add_parser("train", help="Latih satu konfigurasi.")
    train.add_argument("experiment", choices=[f"E{i:02}" for i in range(1, 13)])
    train.add_argument("--run-tag", default="run_01")
    for name, help_text in [
        ("summary", "Bandingkan hasil validation dengan rangkaian original."),
        ("test", "Evaluasi model terpilih setelah 12 konfigurasi selesai."),
    ]:
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--run-tag", default="run_01")
    args = parser.parse_args()

    if args.command == "prepare":
        from .data import prepare_smote

        _, audit = prepare_smote()
        print(json.dumps(audit, indent=2, ensure_ascii=False))
    elif args.command == "train":
        from .training import train_experiment

        train_experiment(args.experiment, args.run_tag)
    elif args.command == "summary":
        from analisis.perbandingan.rekap import validation_summary

        print(validation_summary(args.run_tag).to_string(index=False))
    else:
        from analisis.perbandingan.rekap import evaluate_selected

        print(evaluate_selected(args.run_tag).to_string(index=False))


if __name__ == "__main__":
    main()
