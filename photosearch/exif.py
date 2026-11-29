"""EXIF metadata extraction for JPEG and ARW files.

Extracts date, GPS, camera info, and image dimensions.
Uses exifread for broad format support including Sony ARW.
"""

import os
from datetime import datetime
from pathlib import Path
from typing import Optional

import exifread


def _mtime_iso(filepath: str) -> Optional[str]:
    """Return the file's mtime formatted as 'YYYY-MM-DD HH:MM:SS', or None.

    Used as the `date_created` fallback when EXIF has no capture date. For
    camera-to-disk files, mtime usually ≈ capture time; for re-encoded
    photos (e.g. Google Takeout) it's "last written", still far better
    than nothing.
    """
    try:
        ts = os.path.getmtime(filepath)
    except OSError:
        return None
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def extract_exif(filepath: str) -> dict:
    """Extract EXIF metadata from a JPEG or ARW file.

    Returns a dict with normalized keys ready for db.add_photo().
    Missing fields are None.
    """
    result = {
        "filepath": str(Path(filepath).resolve()),
        "filename": os.path.basename(filepath),
        "date_taken": None,
        "date_created": _mtime_iso(filepath),
        "gps_lat": None,
        "gps_lon": None,
        "camera_make": None,
        "camera_model": None,
        "focal_length": None,
        "exposure_time": None,
        "f_number": None,
        "iso": None,
        "image_width": None,
        "image_height": None,
    }

    try:
        with open(filepath, "rb") as f:
            tags = exifread.process_file(f, details=False)
    except Exception:
        return _png_dims(filepath, result)

    # Date
    for date_tag in ("EXIF DateTimeOriginal", "EXIF DateTimeDigitized", "Image DateTime"):
        if date_tag in tags:
            result["date_taken"] = str(tags[date_tag]).replace(":", "-", 2)
            break

    # Camera info
    if "Image Make" in tags:
        result["camera_make"] = str(tags["Image Make"]).strip()
    if "Image Model" in tags:
        result["camera_model"] = str(tags["Image Model"]).strip()
    if "EXIF FocalLength" in tags:
        result["focal_length"] = str(tags["EXIF FocalLength"])
    if "EXIF ExposureTime" in tags:
        result["exposure_time"] = str(tags["EXIF ExposureTime"])
    if "EXIF FNumber" in tags:
        result["f_number"] = str(tags["EXIF FNumber"])
    if "EXIF ISOSpeedRatings" in tags:
        try:
            result["iso"] = int(str(tags["EXIF ISOSpeedRatings"]))
        except ValueError:
            pass

    # Image dimensions (from EXIF, not pixel decoding — fast)
    for w_tag in ("EXIF ExifImageWidth", "Image ImageWidth"):
        if w_tag in tags:
            try:
                result["image_width"] = int(str(tags[w_tag]))
            except ValueError:
                pass
            break
    for h_tag in ("EXIF ExifImageLength", "Image ImageLength"):
        if h_tag in tags:
            try:
                result["image_height"] = int(str(tags[h_tag]))
            except ValueError:
                pass
            break

    # EXIF width/height are RAW sensor dims; for 90/270 rotations (orientation
    # 5-8) the displayed image — and the InsightFace bboxes, which are computed
    # on the EXIF-oriented image — are transposed. Store the ORIENTED dims so
    # overlays line up. (Orientation 1-4 need no swap.)
    if result["image_width"] and result["image_height"] and "Image Orientation" in tags:
        try:
            orient = int(tags["Image Orientation"].values[0])
        except (ValueError, TypeError, IndexError, AttributeError):
            s = str(tags["Image Orientation"])
            orient = 6 if ("90" in s or "270" in s) else 1
        if orient in (5, 6, 7, 8):
            result["image_width"], result["image_height"] = (
                result["image_height"], result["image_width"])

    # GPS
    gps_lat = _extract_gps_coord(tags, "GPS GPSLatitude", "GPS GPSLatitudeRef")
    gps_lon = _extract_gps_coord(tags, "GPS GPSLongitude", "GPS GPSLongitudeRef")
    if gps_lat is not None:
        result["gps_lat"] = gps_lat
    if gps_lon is not None:
        result["gps_lon"] = gps_lon

    return _png_dims(filepath, result)


def _png_dims(filepath: str, result: dict) -> dict:
    """Fill a PNG's missing width/height from its header (no pixel decode).

    PNGs rarely carry EXIF dimensions, and face overlays need the oriented
    size. An eXIf orientation of 5-8 swaps them, like the EXIF path above.
    """
    if result["image_width"] or not filepath.lower().endswith(".png"):
        return result
    try:
        from PIL import Image
        with Image.open(filepath) as im:
            w, h = im.size
            orient = int(im.getexif().get(0x0112, 1) or 1)
    except Exception:
        return result
    if orient in (5, 6, 7, 8):
        w, h = h, w
    result["image_width"], result["image_height"] = w, h
    return result


def _extract_gps_coord(tags: dict, coord_tag: str, ref_tag: str) -> Optional[float]:
    """Convert EXIF GPS DMS (degrees/minutes/seconds) to decimal degrees."""
    if coord_tag not in tags:
        return None
    try:
        values = tags[coord_tag].values
        degrees = _ratio_to_float(values[0])
        minutes = _ratio_to_float(values[1])
        seconds = _ratio_to_float(values[2])
        decimal = degrees + minutes / 60.0 + seconds / 3600.0

        if ref_tag in tags:
            ref = str(tags[ref_tag]).strip().upper()
            if ref in ("S", "W"):
                decimal = -decimal
        return round(decimal, 7)
    except (IndexError, ValueError, ZeroDivisionError, AttributeError):
        return None


def _ratio_to_float(ratio) -> float:
    """Convert an exifread Ratio to float."""
    if hasattr(ratio, "num") and hasattr(ratio, "den"):
        if ratio.den == 0:
            return 0.0
        return ratio.num / ratio.den
    return float(ratio)


def find_raw_pair(jpeg_path: str) -> Optional[str]:
    """Check if a matching ARW file exists alongside a JPEG.

    Given 'DSC04878.JPG', looks for 'DSC04878.ARW' in the same directory.
    Returns the ARW path if found, else None.
    """
    p = Path(jpeg_path)
    for ext in (".ARW", ".arw"):
        raw_path = p.with_suffix(ext)
        if raw_path.exists():
            return str(raw_path)
    return None
