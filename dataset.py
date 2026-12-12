import os
import shutil
import hashlib
import xml.etree.ElementTree as ET
import pandas as pd
import cv2

egypli_path = "data/EgyPLI"
clef_path = "data/ImageCLEF"
output_path = "data_organized"

min_images = 30    
max_classes = None  


def get_tag(root, tag):
    node = root.find(".//" + tag)
    if node is not None and node.text:
        return node.text.strip()
    return None


def read_xml(xml_file):
    root = ET.parse(xml_file).getroot()
    genus = get_tag(root, "Genus")
    species = get_tag(root, "Species")
    if genus and species:
        label = genus + " " + species
    else:
        label = get_tag(root, "Taxon") or "unknown"
    acq_type = (get_tag(root, "Type") or "unknown").lower()
    content = (get_tag(root, "Content") or "unknown").lower()
    return label, acq_type, content


def scan_datasets():
    data = []

    for folder in os.listdir(egypli_path):
        folder_path = os.path.join(egypli_path, folder)
        if not os.path.isdir(folder_path):
            continue
        for img in os.listdir(folder_path):
            if img.lower().endswith((".jpg", ".jpeg", ".png")):
                data.append([os.path.join(folder_path, img), folder, "egypli", "pseudoscan", "leaf"])

    for root_dir, dirs, files in os.walk(clef_path):
        for img in files:
            if not img.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            img_path = os.path.join(root_dir, img)
            xml_path = os.path.splitext(img_path)[0] + ".xml"
            if os.path.exists(xml_path):
                label, acq_type, content = read_xml(xml_path)
                data.append([img_path, label, "imageclef", acq_type, content])

    df = pd.DataFrame(data, columns=["image_path", "original_label", "source", "acquisition_type", "content"])
    df.to_csv("metadata_raw.csv", index=False)

    labels = df.groupby(["source", "original_label"]).size().reset_index(name="count")
    labels["unified"] = labels["original_label"]
    labels.to_csv("label_map.csv", index=False)

    print(df.groupby(["source", "acquisition_type", "content"]).size())
    print("done, now edit label_map.csv")


def get_hash(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def build_dataset():
    df = pd.read_csv("metadata_raw.csv")
    labels = pd.read_csv("label_map.csv")

    df = df.merge(labels[["source", "original_label", "unified"]], on=["source", "original_label"], how="left")
    df["label"] = df["unified"].fillna(df["original_label"])

    df = df[df["label"] != "unknown"]

    df = df[~df["content"].str.contains("foliage|dead", na=False)]

    df["ok"] = df["image_path"].apply(lambda p: cv2.imread(p) is not None)
    print("broken images:", (~df["ok"]).sum())
    df = df[df["ok"]].drop(columns=["ok"])

    df["hash"] = df["image_path"].apply(get_hash)
    print("duplicate images:", df["hash"].duplicated().sum())
    df = df.drop_duplicates("hash")

    counts = df["label"].value_counts()
    counts = counts[counts >= min_images]
    if max_classes:
        counts = counts.head(max_classes)
    df = df[df["label"].isin(counts.index)].copy()

    new_paths = []
    for i, row in df.iterrows():
        class_folder = os.path.join(output_path, row["label"].replace(" ", "_"))
        os.makedirs(class_folder, exist_ok=True)
        new_name = row["source"] + "_" + os.path.basename(row["image_path"])
        new_path = os.path.join(class_folder, new_name)
        shutil.copy(row["image_path"], new_path)
        new_paths.append(new_path)

    df["image_path"] = new_paths
    df = df.drop(columns=["unified", "hash"])
    df.to_csv("metadata.csv", index=False)

    print("number of classes:", len(counts))
    print(pd.crosstab(df["label"], df["source"]))


if __name__ == "__main__":
    step = "scan"

    if step == "scan":
        scan_datasets()
    else:
        build_dataset()
