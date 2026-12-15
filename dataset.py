import argparse
import filecmp
import hashlib
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

if __package__:
    from .preprocessing import default_metadata, read_image
else:
    from preprocessing import default_metadata, read_image

egypli_path = "data/EgyPLI"
clef_path = "data/ImageCLEF"
output_path = "data_organized"
min_images = 30
max_classes = None

EXTENSIONS = {".jpg", ".jpeg", ".png"}
KEYS = ["source", "original_label"]
RAW = ["image_path", "original_label", "source", "acquisition_type", "content"]
EXTRA = ["split", "plant_id"]


def image_files(folder):
    for path in sorted(Path(folder).rglob("*")):
        if path.suffix.lower() in EXTENSIONS and "__MACOSX" not in path.parts:
            if path.is_file() and not path.name.startswith("."):
                yield path


def get_tag(root, tag):
    text = root.findtext(".//" + tag)
    return text.strip() if text and text.strip() else None


def read_xml(xml_file, include_id=False):
    root = ET.parse(xml_file).getroot()
    genus = get_tag(root, "Genus")
    species = get_tag(root, "Species")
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
        if split == "test":
            truth = image.parent.parent / "TestXmlWithGroundTruth" / xml.name
            if truth.is_file():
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
    frame = read_csv(manifest, ["path", "source", "original_label"])
    for row in frame.itertuples(index=False):
        image = (root / row.path.replace("\\", "/")).resolve()
        if root not in image.parents:
            raise ValueError(f"Image outside dataset: {row.path}")
        source = row.source.strip().lower()
        split = getattr(row, "split", "").strip().lower() or "unassigned"
        capture = getattr(row, "capture_type", "").strip().lower()
        content = getattr(row, "content", "").strip().lower()
        plant = getattr(row, "plant_id", "")
        if source == "egypli":
            capture = capture or "natural"
            content = content or "leaf"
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


def scan_datasets(manifest=None, out="."):
    out = Path(out)
    if (out / "metadata_raw.csv").exists():
        read_csv(out / "metadata_raw.csv", RAW)
    rows = manifest_rows(manifest) if manifest else folder_rows()
    frame = pd.DataFrame(rows, columns=RAW + EXTRA)
    if frame.empty:
        raise ValueError("No images found. Check data/EgyPLI and data/ImageCLEF or use --manifest.")
    labels = frame.groupby(KEYS).size().reset_index(name="count")
    mapping = out / "label_map.csv"
    if mapping.exists():
        previous = read_csv(mapping, KEYS + ["unified"])
        labels = labels.merge(previous[KEYS + ["unified"]], on=KEYS, how="left", validate="1:1")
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
    if frame["content"].eq("unknown").any():
        print("Unknown content cannot be filtered. Check the source XML metadata.")
    return frame


def get_hash(path):
    try:
        image = read_image(path)
    except ValueError:
        return None
    digest = hashlib.sha256(str(image.shape).encode())
    digest.update(image)
    return digest.hexdigest()


def clean_images(frame, include_all):
    valid = ~frame["label"].str.lower().isin(["", "unknown"])
    if not include_all:
        valid &= ~frame["content"].str.contains("foliage|dead", case=False)
    print(f"Excluded by label or content: {(~valid).sum()}")
    frame = frame.loc[valid].copy()
    frame["hash"] = frame["image_path"].map(get_hash)
    print(f"Unreadable images: {frame['hash'].isna().sum()}")
    frame = frame.dropna(subset=["hash"])

    conflicts = frame.groupby("hash")["label"].transform("nunique") > 1
    print(f"Images with conflicting labels: {conflicts.sum()}")
    frame = frame.loc[~conflicts].copy()
    frame["priority"] = frame["split"].map({"test": 0, "val": 1, "validation": 1}).fillna(2)
    frame = frame.sort_values("priority", kind="stable")
    print(f"Duplicate images: {frame['hash'].duplicated().sum()}")
    return frame.drop_duplicates("hash").sort_index()


def safe_name(name):
    name = re.sub(r'[\s<>:"/\\|?*\x00-\x1f]+', "_", name).strip(". ")
    if not name:
        raise ValueError("Empty folder or file name. Review label_map.csv.")
    return name


def planned_files(frame):
    names = {label: safe_name(label) for label in frame["label"].unique()}
    if len({name.casefold() for name in names.values()}) != len(names):
        raise ValueError("Two labels produce the same folder name. Review label_map.csv.")

    used = set()
    for row in frame.itertuples(index=False):
        src = Path(row.image_path)
        name = safe_name(row.source) + "_" + src.name
        relative = Path(names[row.label]) / name
        if relative.as_posix().casefold() in used:
            relative = relative.with_name(f"{row.hash}_{name}")
        used.add(relative.as_posix().casefold())
        yield src, relative


def matching_folder(metadata, files):
    if not metadata.is_file():
        return None
    previous = read_csv(metadata, RAW + ["label"])
    if previous.empty or len(previous) != len(files):
        return None
    first = Path(previous["image_path"].iloc[0])
    if not first.parts or not re.fullmatch(re.escape(output_path) + r"(_[0-9]+)?", first.parts[0]):
        return None
    folder = metadata.parent / first.parts[0]
    if folder.is_symlink() or not folder.is_dir():
        return None
    expected = {folder / relative for _, relative in files}
    listed = {metadata.parent / name for name in previous["image_path"]}
    if expected != listed or expected != {p for p in folder.rglob("*") if p.is_file()}:
        return None
    if all(filecmp.cmp(src, folder / relative, shallow=False) for src, relative in files):
        return folder
    return None


def new_output_folder(out):
    folder = out / output_path
    number = 1
    while True:
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            number += 1
            folder = out / f"{output_path}_{number}"


def organize(frame, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    metadata = out / "metadata.csv"
    files = list(planned_files(frame))
    folder = matching_folder(metadata, files)
    if folder is None:
        folder = new_output_folder(out)
        print(f"Copying images to {folder}", flush=True)
        for src, relative in files:
            destination = folder / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            with src.open("rb") as source, destination.open("xb") as target:
                shutil.copyfileobj(source, target)
    else:
        print(f"Reusing verified images in {folder}")

    result = frame[RAW + ["label"] + EXTRA].copy()
    result["image_path"] = [(Path(folder.name) / relative).as_posix() for _, relative in files]
    with TemporaryDirectory(dir=out) as temp:
        staged_csv = Path(temp) / "metadata.csv"
        result.to_csv(staged_csv, index=False)
        staged_csv.replace(metadata)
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
    labels = read_csv(out / "label_map.csv", KEYS + ["unified"])
    frame = raw.merge(labels[KEYS + ["unified"]], on=KEYS, how="left", validate="m:1")
    unified = frame["unified"].fillna("").str.strip()
    frame["label"] = unified.where(unified != "", frame["original_label"]).str.strip()
    frame = clean_images(frame, include_all)

    candidates = frame[frame["split"].isin(["train", "unassigned"])]
    counts = candidates.groupby("label").size().sort_values(ascending=False, kind="stable")
    counts = counts[counts >= minimum]
    if limit is not None:
        counts = counts.head(limit)
    if counts.empty:
        raise ValueError("No eligible classes. Check image paths, label_map.csv and --min-images.")
    selected = frame[frame["label"].isin(counts.index)]
    result = organize(selected, out)
    print(f"Ready: {len(result)} images in {len(counts)} classes. See {out / 'metadata.csv'}")
    print(pd.crosstab(result["source"], result["split"]).to_string())
    return result


def check_prepared(metadata):
    rows = read_csv(metadata, RAW + ["label"])
    if rows.empty or rows["image_path"].duplicated().any():
        raise ValueError(f"Expected one row per image in {metadata}")
    for name in rows["image_path"]:
        path = metadata.parent / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing image: {path}. Extract the entire ZIP first.")
    print(f"Ready: {len(rows)} images in {rows['label'].nunique()} classes. See {metadata}")
    print("Run python preprocessing.py to process the images.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", nargs="?", choices=["scan", "build", "all"])
    parser.add_argument("--manifest", type=Path, help="Merged manifest.csv next to images/")
    parser.add_argument("--out", type=Path, default=Path("."), help="Folder for CSVs and data_organized")
    parser.add_argument("--min-images", type=int, default=min_images, help="Minimum non-test examples per label")
    parser.add_argument("--max-classes", type=int, default=max_classes, help="Keep the N largest eligible classes")
    parser.add_argument("--include-all", action="store_true", help="Also keep foliage and dead leaves")
    args = parser.parse_args()
    step = args.step
    if len(sys.argv) == 1:
        metadata = default_metadata()
        has_sources = Path(egypli_path).is_dir() or Path(clef_path).is_dir()
        if metadata.is_file() and not has_sources and not Path("metadata_raw.csv").exists():
            check_prepared(metadata)
            return
    if step == "build" and args.manifest:
        parser.error("Use scan or all with --manifest.")
    if step is None:
        scanned = all((args.out / file).exists() for file in ("metadata_raw.csv", "label_map.csv"))
        step = "build" if scanned and not args.manifest else "all"
    if step in ("scan", "all"):
        scan_datasets(args.manifest, args.out)
    if step in ("build", "all"):
        build_dataset(args.out, args.min_images, args.max_classes, args.include_all)


if __name__ == "__main__":
    main()
