"""Command line: python -m zelta <command> --help"""
import argparse
import json
import sys
from pathlib import Path

from .config import DeviceConfig, TrainConfig

PICTURES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _colour(text):
    values = [int(v) for v in text.split(",")]
    if len(values) != 3 or not all(0 <= v <= 255 for v in values):
        raise argparse.ArgumentTypeError("a colour looks like 0,0,255")
    return values


def parser():
    root = argparse.ArgumentParser(prog="zelta", description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)

    p = sub.add_parser("check", help="check that a dataset follows the image and mask format")
    p.add_argument("data")

    p = sub.add_parser("convert", help="make black and white masks from another dataset's labels")
    p.add_argument("--images", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--water-ids", type=int, nargs="+", help="label numbers that mean water")
    p.add_argument("--water-colours", type=_colour, nargs="+", help="RGB colours that mean water, like 0,0,255")
    p.add_argument("--ignore-suffix", default="", help="ending that only the label files have")

    p = sub.add_parser("train", help="train the water model")
    p.add_argument("data")
    p.add_argument("--config", default="configs/accurate.yaml")
    p.add_argument("--out", default="runs/water")
    p.add_argument("--init-from", help="start from another trained model, such as one trained on public data")
    p.add_argument("--resume", action="store_true", help="continue an interrupted run")

    p = sub.add_parser("compare", help="train several setups and rank them")
    p.add_argument("data")
    p.add_argument("--configs", nargs="+", default=["configs/accurate.yaml", "configs/fast.yaml"])
    p.add_argument("--out", default="runs/compare")

    p = sub.add_parser("evaluate", help="score a model on its held-out test images")
    p.add_argument("weights")
    p.add_argument("data")
    p.add_argument("--all", action="store_true", help="score every pair; use for a dataset not used in training")

    p = sub.add_parser("run", help="water, distance and alerts on a picture, video or camera number")
    p.add_argument("weights")
    p.add_argument("source")
    p.add_argument("--device-config", default="configs/device.yaml")
    p.add_argument("--tilt", help="CSV of motion-sensor tilt for a video: time_s,pitch_deg,roll_deg")
    p.add_argument("--out", help="save the marked picture or video here")
    p.add_argument("--events", help="save the alert changes here (video or camera)")
    p.add_argument("--fast", action="store_true", help="skip the mirrored second look, about twice as fast")

    p = sub.add_parser("export", help="save the model as ONNX for a small device")
    p.add_argument("weights")
    p.add_argument("out")
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "check":
        from .data import check_dataset
        report = check_dataset(args.data)
        print(report)
        return 0 if report.ok else 1
    if args.command == "convert":
        from .convert import convert_labels
        written, skipped = convert_labels(args.images, args.labels, args.out, args.water_ids,
                                          args.water_colours, args.ignore_suffix)
        print(f"Wrote {written} pairs to {args.out}")
        if skipped:
            print(f"Left out {len(skipped)} images without a label, such as {', '.join(skipped[:5])}")
        return 0 if written else 1
    if args.command == "train":
        from .train import evaluate, train
        best = train(args.data, TrainConfig.load(args.config), args.out, args.init_from, args.resume)
        print("Held-out test:", json.dumps(evaluate(best, args.data, best.parent / "splits.json"), indent=1))
        return 0
    if args.command == "compare":
        from .train import compare
        for row in compare(args.data, {Path(c).stem: TrainConfig.load(c) for c in args.configs}, args.out):
            print(f"{row['setup']:20s} validation IoU {row['val_iou']:.3f}")
        return 0
    if args.command == "evaluate":
        from .train import evaluate
        splits = None if args.all else Path(args.weights).parent / "splits.json"
        print(json.dumps(evaluate(args.weights, args.data, splits), indent=1))
        return 0
    if args.command == "export":
        from .export import export_onnx
        print("Saved", export_onnx(args.weights, args.out))
        return 0

    from .live import TiltLog, Zelta, run_picture, run_stream
    app = Zelta(args.weights, DeviceConfig.load(args.device_config), flip=not args.fast)
    if Path(args.source).suffix.lower() in PICTURES:
        level, _, text = run_picture(app, args.source, args.out)
        print(level.name, "|", text)
        return 0
    if not args.tilt:
        print("No motion sensor data: using the fixed mounting angle, so distances drift when the body leans.")
    run_stream(app, args.source, TiltLog(args.tilt) if args.tilt else None, args.out, args.events,
               on_change=lambda t, level, text: print(f"{t:7.2f}s  {level.name:8s} {text}", flush=True))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as error:
        sys.exit(f"Error: {error}")
