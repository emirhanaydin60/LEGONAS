"""Prepare an auditable group-disjoint medical-data manifest."""

import argparse
import json

from nas.medical import prepare_manifest, read_isic2019, read_label_group_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("isic2019", "brain_tumor", "medical"), required=True)
    parser.add_argument("--root", required=True, help="Root containing all images")
    parser.add_argument("--input", help="CSV with image,label,group columns (non-ISIC)")
    parser.add_argument("--ground-truth", help="Official ISIC2019 one-hot ground-truth CSV")
    parser.add_argument("--groups", help="CSV with image,group columns (ISIC)")
    parser.add_argument("--image-dir", default=".", help="ISIC image directory relative to root")
    parser.add_argument("--classes", nargs="+", help="Ordered ISIC ground-truth class columns")
    parser.add_argument("--output", required=True, help="New manifest path; never overwrites")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=.2)
    parser.add_argument("--test-fraction", type=float, default=.2)
    args = parser.parse_args()
    if args.kind == "isic2019":
        if not args.ground_truth or not args.groups or not args.classes or args.input:
            parser.error("ISIC requires --ground-truth, --groups and --classes, not --input")
        rows = read_isic2019(args.ground_truth, args.groups, args.classes, args.image_dir)
    else:
        if not args.input or args.ground_truth or args.groups or args.classes:
            parser.error("Medical and brain_tumor require --input only")
        rows = read_label_group_csv(args.input)
    report = prepare_manifest(rows, args.root, args.output, args.seed,
                              args.validation_fraction, args.test_fraction)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
