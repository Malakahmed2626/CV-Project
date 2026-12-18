import argparse
import hashlib
import random
import re
import shutil
import xml.etree.ElementTree as ET
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd

egypli_path = "data/EgyPLI"
clef_path = "data/ImageCLEF"
output_path = "data_organized"
split_output_path = "data_splitted"
min_images = 30
max_classes = None
SEED = 42
EXTENSIONS = {".jpg", ".jpeg", ".png"}
KEYS = ["source", "original_label"]
RAW = ["image_path", "original_label", "source", "acquisition_type", "content"]
EXTRA = ["split", "plant_id"]


def image_files(folder):
    folder = Path(folder)
    if not folder.is_dir():
        return
    for path in sorted(folder.rglob("*")):
        if (path.suffix.lower() in EXTENSIONS and path.is_file()
                and "__MACOSX" not in path.parts and not path.name.startswith(".")):
            yield path


def get_tag(root, tag):
    return (root.findtext(".//" + tag) or "").strip() or None


def read_xml(xml_file, include_id=False):
    root = ET.parse(xml_file).getroot()
    genus, species = get_tag(root, "Genus"), get_tag(root, "Species")
    label = f"{genus} {species}" if genus and species else get_tag(root, "Taxon") or "unknown"
    capture = (get_tag(root, "Type") or "unknown").lower()
    content = (get_tag(root, "Content") or "unknown").lower()
    if include_id:
        return label, capture, content, get_tag(root, "IndividualPlantId") or ""
    return label, capture, content


def folder_rows():
    for image in image_files(egypli_path):
        yield [str(image), image.parent.name, "egypli", "natural", "leaf", "unassigned", ""]

    for image in image_files(clef_path):
        split = image.parent.name.lower()
        if split not in {"train", "test"}:
            split = "unassigned"
        xml = image.with_suffix(".xml")
        truth = image.parent.parent / "TestXmlWithGroundTruth" / xml.name
        if split == "test" and truth.is_file():
            xml = truth
        try:
            label, capture, content, plant = read_xml(xml, include_id=True)
        except (OSError, ET.ParseError) as error:
            print(f"Skipping {image}: {error}")
            continue
        yield [str(image), label, "imageclef", capture, content, split, plant]


def read_csv(path, required):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}")
    return frame


def manifest_rows(manifest):
    manifest = Path(manifest)
    root = manifest.parent.resolve()
    frame = read_csv(manifest, ["path"] + KEYS)
    for row in frame.itertuples(index=False):
        image = (root / row.path.replace("\\", "/")).resolve()
        if root not in image.parents:
            raise ValueError(f"Image outside dataset: {row.path}")
        if not image.is_file():
            raise FileNotFoundError(image)

        source = row.source.strip().lower()
        split = getattr(row, "split", "").strip().lower() or "unassigned"
        capture = getattr(row, "capture_type", "").strip().lower()
        content = getattr(row, "content", "").strip().lower()
        plant = getattr(row, "plant_id", "")
        if source == "egypli":
            capture, content = capture or "natural", content or "leaf"
        elif source in {"imageclef", "imageclef2011"}:
            source = "imageclef"
            if split in {"train", "test"}:
                name = image.stem.rsplit("_", 1)[-1] + ".xml"
                xml = root / "metadata" / split / name
                if xml.is_file():
                    label, capture, content, plant = read_xml(xml, include_id=True)
                    if label != "unknown" and label != row.original_label:
                        raise ValueError(f"XML and manifest labels disagree for {image}")

        yield [str(image), row.original_label, source, capture or "unknown",
               content or "unknown", split, plant]


def _merge_labels(frame, mapping, validate):
    columns = KEYS + ["unified"]
    labels = read_csv(mapping, columns)
    return frame.merge(labels[columns], on=KEYS, how="left", validate=validate)


def scan_datasets(manifest=None, out="."):
    out = Path(out)
    rows = manifest_rows(manifest) if manifest else folder_rows()
    frame = pd.DataFrame(rows, columns=RAW + EXTRA)
    if frame.empty:
        raise ValueError("No images found. Check dataset paths.")

    labels = frame.groupby(KEYS).size().reset_index(name="count")
    mapping = out / "label_map.csv"
    if mapping.exists():
        labels = _merge_labels(labels, mapping, "1:1")
        labels["unified"] = labels["unified"].fillna(labels["original_label"])
    else:
        labels["unified"] = labels["original_label"]

    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as temp:
        for name, table in [("label_map.csv", labels), ("metadata_raw.csv", frame)]:
            path = Path(temp) / name
            table.to_csv(path, index=False)
            path.replace(out / name)

    print(f"Scanned {len(frame)} images. Review {mapping} to unify labels.")
    print(frame.groupby(["source", "content"]).size().to_string())
    return frame


def get_hash(path):
    if __package__:
        from .preprocessing import read_image
    else:
        from preprocessing import read_image

    try:
        image = read_image(path)
    except (ValueError, OSError):
        return None
    digest = hashlib.sha256(str(image.shape).encode())
    digest.update(image)
    return digest.hexdigest()


def clean_images(frame, include_all=False):
    valid = ~frame["label"].str.lower().isin(["", "unknown"])
    if not include_all:
        valid &= ~frame["content"].str.contains("foliage|dead", case=False, na=False)
    print(f"Excluded by label or content: {(~valid).sum()}")

    frame = frame.loc[valid].copy()
    frame["hash"] = frame["image_path"].map(get_hash)
    print(f"Unreadable images: {frame['hash'].isna().sum()}")
    frame = frame.dropna(subset=["hash"])

    conflicts = frame.groupby("hash")["label"].transform("nunique") > 1
    print(f"Images with conflicting labels: {conflicts.sum()}")
    frame = frame.loc[~conflicts]
    print(f"Duplicate images: {frame['hash'].duplicated().sum()}")
    return frame.drop_duplicates("hash", keep="first").copy()


def safe_name(name):
    name = re.sub(r'[\s<>:"/\\|?*\x00-\x1f]+', "_", str(name)).strip(". ")
    if not name:
        raise ValueError("Empty folder or file name. Review label_map.csv.")
    return name


def planned_files(frame):
    names = {label: safe_name(label) for label in frame["label"].unique()}
    if len({name.casefold() for name in names.values()}) != len(names):
        raise ValueError("Two labels produce the same folder name.")

    used = set()
    for row in frame.itertuples(index=False):
        src = Path(row.image_path)
        name = f"{safe_name(row.source)}_{src.name}"
        relative = Path(names[row.label]) / name
        if relative.as_posix().casefold() in used:
            relative = relative.with_name(f"{row.hash}_{name}")
        used.add(relative.as_posix().casefold())
        yield src, relative


def _copy_image(src, folder, relative):
    target = folder / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, target)
    return (Path(folder.name) / relative).as_posix()


def organize(frame, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = list(planned_files(frame))
    folder = out / output_path
    number = 2
    while folder.exists():
        folder = out / f"{output_path}_{number}"
        number += 1
    folder.mkdir()

    print(f"Copying {len(files)} images to {folder}", flush=True)
    paths = []
    for src, relative in files:
        if not src.is_file():
            raise FileNotFoundError(src)
        paths.append(_copy_image(src, folder, relative))

    result = frame[RAW + ["label"] + EXTRA].copy()
    result["image_path"] = paths
    result.to_csv(out / "metadata.csv", index=False)
    return result


def build_dataset(out=".", minimum=None, limit=None, include_all=False):
    out = Path(out)
    minimum = min_images if minimum is None else minimum
    limit = max_classes if limit is None else limit
    if minimum < 1 or (limit is not None and limit < 1):
        raise ValueError("Use positive numbers for --min-images and --max-classes.")

    raw = read_csv(out / "metadata_raw.csv", RAW)
    if "split" not in raw:
        raw["split"] = "unassigned"
    if "plant_id" not in raw:
        raw["plant_id"] = ""
    frame = _merge_labels(raw, out / "label_map.csv", "m:1")
    unified = frame["unified"].fillna("").str.strip()
    frame["label"] = unified.where(unified != "", frame["original_label"]).str.strip()
    frame = clean_images(frame, include_all)

    counts = frame.groupby("label").size().sort_values(ascending=False, kind="stable")
    counts = counts[counts >= minimum]
    if limit is not None:
        counts = counts.head(limit)
    if counts.empty:
        raise ValueError("No eligible classes. Check labels and --min-images.")

    result = organize(frame[frame["label"].isin(counts.index)], out)
    print(f"\nReady: {len(result)} images in {len(counts)} classes.")
    print(pd.crosstab(result["source"], result["split"]).to_string())
    print(f"Organized folder: {out / result['image_path'].iloc[0].split('/')[0]}")
    return result


def split_dataset(out=".", destination=split_output_path, seed=SEED):
    out = Path(out)
    metadata = out / "metadata.csv"
    if not metadata.is_file():
        raise FileNotFoundError("Run python dataset.py build first.")
    df = read_csv(metadata, RAW + ["label"]).reset_index(drop=True)
    if df.empty:
        raise ValueError("Organized dataset is empty.")

    df["group_id"] = [
        f"{row.source}_{row.label}_{row.plant_id.strip()}"
        if row.plant_id.strip() else f"individual_{i}"
        for i, row in enumerate(df.itertuples(index=False))
    ]
    rng = random.Random(seed)
    names = ["train", "validation", "test"]
    assignments = {}
    train_only_classes = []

    for label, class_df in df.groupby("label"):
        groups = list(class_df.groupby("group_id", sort=False).size().items())
        if len(groups) < 3:
            train_only_classes.append((label, len(class_df), len(groups)))
            assignments.update({group_id: "train" for group_id, _ in groups})
            continue

        rng.shuffle(groups)
        groups.sort(key=lambda item: item[1], reverse=True)
        total = len(class_df)
        targets = {"train": total * 0.70, "validation": total * 0.15, "test": total * 0.15}
        current = dict.fromkeys(names, 0)

        for i, (group_id, size) in enumerate(groups):
            if i < 3:
                chosen = names[i]
            else:
                chosen = max(
                    names,
                    key=lambda name: (targets[name] - current[name]) / max(targets[name], 1)
                )
            assignments[group_id] = chosen
            current[chosen] += size

    df["split"] = df["group_id"].map(assignments)
    if df["split"].isna().any():
        raise ValueError("Some images were not assigned to a split.")

    splits = {name: df[df["split"] == name].copy() for name in names}
    group_sets = {name: set(part["group_id"]) for name, part in splits.items()}
    for a, b in combinations(names, 2):
        assert group_sets[a].isdisjoint(group_sets[b]), f"Plant-group leakage between {a} and {b}."

    destination = out / destination
    if destination.exists():
        raise FileExistsError(
            f"{destination} already exists. Rename or remove the previous split output first."
        )
    destination.mkdir(parents=True)

    for name, part in splits.items():
        print(f"\nCreating {name}: {len(part)} images", flush=True)
        paths = []
        for row in part.itertuples(index=False):
            source = out / row.image_path
            if not source.is_file():
                raise FileNotFoundError(f"Missing organized image: {source}")
            relative = Path(name) / safe_name(row.label) / source.name
            paths.append(_copy_image(source, destination, relative))
        part["image_path"] = paths

    result = pd.concat(splits.values(), ignore_index=True).drop(columns=["group_id"])
    result.to_csv(destination / "metadata.csv", index=False)

    print("\n========== SPLIT SUMMARY ==========")
    for name, part in splits.items():
        print(f"{name}: {len(part)} images | {part['label'].nunique()} classes | "
              f"{part['source'].nunique()} sources")
    for title, column in [("Source", "source"), ("Class", "label")]:
        print(f"\n{title} distribution:")
        table = pd.crosstab(result[column], result["split"])
        print(table.reindex(columns=names, fill_value=0).to_string())

    print("\nClasses assigned to TRAIN only:")
    if not train_only_classes:
        print("None")
    for label, images, groups in train_only_classes:
        print(f"- {label}: {images} images, {groups} independent group(s)")
    print("\nNo plant-group leakage detected.")
    print(f"\nSplit dataset saved to: {destination}")
    return result


def check_prepared(metadata):
    rows = read_csv(metadata, RAW + ["label"])
    if rows.empty or rows["image_path"].duplicated().any():
        raise ValueError(f"Expected one row per image in {metadata}")
    for name in rows["image_path"]:
        path = metadata.parent / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing image: {path}")
    print(f"Ready: {len(rows)} images in {rows['label'].nunique()} classes.")


def main():
    parser = argparse.ArgumentParser(description="Leaf dataset preparation pipeline")
    parser.add_argument("step", nargs="?", choices=["scan", "build", "split", "all"])
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path, default=Path("."))
    parser.add_argument("--min-images", type=int, default=min_images)
    parser.add_argument("--max-classes", type=int, default=max_classes)
    parser.add_argument("--include-all", action="store_true")
    args = parser.parse_args()

    step = args.step
    if step is None:
        scanned = all((args.out / file).exists() for file in ["metadata_raw.csv", "label_map.csv"])
        step = "build" if scanned else "all"
    if step == "split" and args.manifest:
        parser.error("--manifest is only used with scan or all.")
    if step in ("scan", "all"):
        scan_datasets(args.manifest, args.out)
    if step in ("build", "all"):
        build_dataset(args.out, args.min_images, args.max_classes, args.include_all)
    if step == "split":
        split_dataset(args.out)

if __name__ == "__main__":
    main()
