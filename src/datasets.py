from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import cv2
import numpy as np


def load_page(image_path, annotation_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot read {image_path}")
    annotation_path = Path(annotation_path)
    if annotation_path.suffix == ".dat":
        truth = np.fromfile(annotation_path, dtype="<i4").reshape(image.shape)
        if truth.min() < 0 or truth.max() >= 65536 or np.any((truth > 0) & (image != 0)):
            raise ValueError(f"Incompatible contest labels in {annotation_path}")
    else:
        truth = cv2.imread(str(annotation_path), cv2.IMREAD_UNCHANGED)
        if truth is None or truth.ndim != 2 or truth.shape != image.shape:
            raise ValueError(f"Incompatible label PNG in {annotation_path}")
    return image, truth


def historical_sample(archive, image_member, xml_member, max_edge):
    image = cv2.imdecode(np.frombuffer(archive.read(image_member), np.uint8), 0)
    root = ET.fromstring(archive.read(xml_member))
    page = root.find(".//{*}Page")
    lines = page.findall(".//{*}TextLine")
    alto = root.tag.endswith("}alto")
    if alto and root.find(".//{*}MeasurementUnit").text != "pixel":
        raise ValueError(f"Unsupported ALTO units in {xml_member}")
    height_name, width_name = ("HEIGHT", "WIDTH") if alto else ("imageHeight", "imageWidth")
    dimensions = int(page.attrib[height_name]), int(page.attrib[width_name])
    if image is None or image.shape != dimensions:
        raise ValueError(f"Inconsistent image dimensions for {image_member}")
    scale = min(1, max_edge / max(image.shape))
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    scale_xy = np.array(image.shape[::-1]) / np.array(dimensions[::-1])
    threshold, _ = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    reference_ink = image <= threshold
    labels = np.zeros(image.shape, np.uint16)
    overlap = np.zeros(image.shape, bool)
    for index, line in enumerate(lines, 1):
        mask = np.zeros(image.shape, np.uint8)
        if alto:
            left, top, width, height = [int(line.attrib[key]) for key in ("HPOS", "VPOS", "WIDTH", "HEIGHT")]
            x0, y0 = np.floor(np.array([left, top])*scale_xy).astype(int)
            x1, y1 = np.ceil(np.array([left+width, top+height])*scale_xy).astype(int)
            mask[max(y0, 0):y1, max(x0, 0):x1] = 1
        else:
            coords = line.find("{*}Coords")
            points = np.rint(np.array([list(map(int, p.split(",")))
                                      for p in coords.attrib["points"].split()]) * scale_xy).astype(np.int32)
            cv2.fillPoly(mask, [points], 1)
        active = (mask > 0) & reference_ink
        overlap |= active & (labels > 0)
        labels[active] = index
    labels[overlap] = 0
    return image, labels, int(overlap.sum()), len(lines)


def prepare_historical(source, out, max_edge):
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source) as archive:
        images = {Path(p).stem.casefold(): p for p in archive.namelist() if p.lower().endswith((".tif", ".tiff"))}
        annotations = {Path(p).stem.casefold(): p for p in archive.namelist() if p.lower().endswith(".xml")}
        if images.keys() != annotations.keys():
            raise ValueError("Unpaired historical annotations")
        for name in sorted(images):
            image, labels, overlap, lines = historical_sample(archive, images[name], annotations[name], max_edge)
            nonempty = int(np.unique(labels[labels > 0]).size)
            if nonempty:
                if not cv2.imwrite(str(out / f"{name}.image.png"), image):
                    raise OSError(name)
                if not cv2.imwrite(str(out / f"{name}.labels.png"), labels):
                    raise OSError(name)
            yield name, overlap, lines, nonempty
