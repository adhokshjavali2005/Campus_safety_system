import argparse
import csv
import os


def download_urfall():
    import kagglehub
    base = kagglehub.dataset_download("shahliza27/ur-fall-detection-dataset")
    return os.path.join(base, "UR_fall_detection_dataset_cam0_rgb")


def build_csv(dataset_root, out_csv):
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    rows = []
    for folder in os.listdir(dataset_root):
        folder_path = os.path.join(dataset_root, folder)
        if not os.path.isdir(folder_path):
            continue

        if folder.startswith("fall"):
            fall = 1
        elif folder.startswith("adl"):
            fall = 0
        else:
            continue

        for file_name in os.listdir(folder_path):
            if not file_name.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            full = os.path.join(folder_path, file_name)
            rel = os.path.relpath(full, os.path.dirname(out_csv))
            rows.append((rel, fall, 0))

    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "fall", "intrusion"])
        writer.writerows(rows)

    print("Wrote", len(rows), "rows to", out_csv)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="download UR Fall dataset via kagglehub")
    parser.add_argument("--dataset", default=None, help="path to UR_fall_detection_dataset_cam0_rgb")
    parser.add_argument("--out", default="dataset/urfall/labels.csv")
    args = parser.parse_args()

    dataset_root = args.dataset
    if args.download:
        dataset_root = download_urfall()
        print("Dataset downloaded to:", dataset_root)
    if not dataset_root:
        raise RuntimeError("Provide --dataset or use --download.")

    build_csv(dataset_root, args.out)


if __name__ == "__main__":
    main()
