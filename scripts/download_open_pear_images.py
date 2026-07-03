"""Download license-cleared Pyrus flowering images into the reserve review area.

The files are deliberately NOT added to the formal dataset. Every image keeps
source, author, licence and observation/page metadata for manual review.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import re
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = ROOT / "backend" / "training"
OUTPUT_DIR = TRAINING_DIR / "reserve" / "images"
JSON_MANIFEST = TRAINING_DIR / "reserve" / "open_image_sources.json"
CSV_MANIFEST = TRAINING_DIR / "reserve" / "open_image_sources.csv"
USER_AGENT = "PearFlowerResearch/1.0 (non-commercial student research)"
INAT_TAXON_ID = 58736  # Pyrus
ALLOWED_LICENSES = {"cc0", "cc-by", "cc-by-sa", "public domain", "pd"}


def api_json(url: str, params: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(
        url + "?" + urllib.parse.urlencode(params),
        headers={"User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def download_bytes(url: str) -> bytes:
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=45) as response:
                data = response.read(25 * 1024 * 1024 + 1)
            if len(data) > 25 * 1024 * 1024:
                raise ValueError("image exceeds 25 MB")
            return data
        except Exception as exc:  # network sources can fail transiently
            last_error = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(str(last_error))


def image_info(data: bytes) -> tuple[str, int, int]:
    with Image.open(io.BytesIO(data)) as image:
        image.verify()
    with Image.open(io.BytesIO(data)) as image:
        width, height = image.size
        image_format = (image.format or "").lower()
    if width < 600 or height < 400:
        raise ValueError(f"image too small: {width}x{height}")
    if image_format not in {"jpeg", "png", "webp"}:
        raise ValueError(f"unsupported image format: {image_format}")
    suffix = ".jpg" if image_format == "jpeg" else f".{image_format}"
    return suffix, width, height


def file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def known_hashes() -> set[str]:
    values: set[str] = set()
    for directory in (
        TRAINING_DIR / "manual" / "images",
        TRAINING_DIR / "raw" / "images",
        OUTPUT_DIR,
    ):
        if not directory.exists():
            continue
        for path in directory.iterdir():
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                try:
                    values.add(hashlib.sha256(path.read_bytes()).hexdigest())
                except OSError:
                    pass
    return values


def plain_text(value: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", html.unescape(value or ""))).strip()


def inaturalist_candidates(limit: int) -> list[dict[str, Any]]:
    if limit <= 0:
        return []
    payload = api_json(
        "https://api.inaturalist.org/v1/observations",
        {
            "taxon_id": INAT_TAXON_ID,
            "photos": "true",
            "quality_grade": "research",
            "term_id": 12,
            "term_value_id": 13,
            "photo_license": "cc0,cc-by,cc-by-sa",
            "per_page": min(limit, 200),
            "page": 1,
            "order_by": "created_at",
        },
    )
    candidates = []
    for observation in payload.get("results", []):
        photos = observation.get("photos") or []
        if not photos:
            continue
        photo = photos[0]
        license_code = str(photo.get("license_code") or "").lower()
        if license_code not in ALLOWED_LICENSES:
            continue
        url = str(photo.get("url") or "").replace("/square.", "/large.")
        if not url:
            continue
        observation_id = observation["id"]
        candidates.append({
            "source": "iNaturalist",
            "remote_id": str(photo.get("id") or observation_id),
            "download_url": url,
            "source_page": f"https://www.inaturalist.org/observations/{observation_id}",
            "license": license_code.upper(),
            "author": str(photo.get("attribution") or observation.get("user", {}).get("login") or ""),
            "species": str(observation.get("taxon", {}).get("name") or "Pyrus"),
            "group_id": f"inat-observation-{observation_id}",
        })
        if len(candidates) >= limit:
            break
    return candidates


def commons_candidates(limit: int) -> list[dict[str, Any]]:
    if limit <= 0:
        return []
    collected: dict[int, dict[str, Any]] = {}
    queries = ("Pyrus flower filetype:bitmap", "Pyrus blossom filetype:bitmap", "pear blossom filetype:bitmap")
    for query in queries:
        payload = api_json(
            "https://commons.wikimedia.org/w/api.php",
            {
                "action": "query",
                "generator": "search",
                "gsrsearch": query,
                "gsrnamespace": 6,
                "gsrlimit": min(limit, 50),
                "prop": "imageinfo",
                "iiprop": "url|extmetadata",
                "iiurlwidth": 1920,
                "format": "json",
                "formatversion": 2,
            },
        )
        for page in payload.get("query", {}).get("pages", []):
            info = (page.get("imageinfo") or [{}])[0]
            metadata = info.get("extmetadata") or {}
            license_name = plain_text(metadata.get("LicenseShortName", {}).get("value", ""))
            normalized = license_name.lower()
            if not any(token in normalized for token in ("cc0", "cc by", "public domain", "pd")):
                continue
            url = info.get("thumburl") or info.get("url")
            if not url:
                continue
            page_id = int(page["pageid"])
            collected[page_id] = {
                "source": "Wikimedia Commons",
                "remote_id": str(page_id),
                "download_url": str(url),
                "source_page": str(info.get("descriptionurl") or ""),
                "license": license_name,
                "author": plain_text(metadata.get("Artist", {}).get("value", "")),
                "species": "Pyrus",
                "group_id": f"commons-file-{page_id}",
            }
            if len(collected) >= limit:
                return list(collected.values())
    return list(collected.values())


def load_manifest() -> list[dict[str, Any]]:
    if not JSON_MANIFEST.exists():
        return []
    try:
        value = json.loads(JSON_MANIFEST.read_text(encoding="utf-8"))
        return value if isinstance(value, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def save_manifest(rows: list[dict[str, Any]]) -> None:
    JSON_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    JSON_MANIFEST.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = [
        "filename", "sha256", "width", "height", "source", "source_page",
        "license", "author", "species", "group_id", "downloaded_at",
    ]
    with CSV_MANIFEST.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="下载开放许可的梨属开花图片到 reserve 审核区")
    parser.add_argument("--inat", type=int, default=140, help="iNaturalist 图片上限")
    parser.add_argument("--commons", type=int, default=30, help="Wikimedia Commons 图片上限")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_manifest()
    recorded = {(row.get("source"), row.get("remote_id")) for row in rows}
    hashes = known_hashes()
    candidates = inaturalist_candidates(args.inat) + commons_candidates(args.commons)
    added = skipped = failed = 0

    for index, candidate in enumerate(candidates, start=1):
        key = (candidate["source"], candidate["remote_id"])
        if key in recorded:
            skipped += 1
            continue
        try:
            data = download_bytes(candidate.pop("download_url"))
            digest = file_hash(data)
            if digest in hashes:
                skipped += 1
                continue
            suffix, width, height = image_info(data)
            prefix = "inat" if candidate["source"] == "iNaturalist" else "commons"
            filename = f"open_{prefix}_{candidate['remote_id']}{suffix}"
            (OUTPUT_DIR / filename).write_bytes(data)
            row = {
                **candidate,
                "filename": filename,
                "sha256": digest,
                "width": width,
                "height": height,
                "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            rows.append(row)
            recorded.add(key)
            hashes.add(digest)
            added += 1
            print(f"[{index}/{len(candidates)}] added {filename} ({width}x{height})")
        except Exception as exc:
            failed += 1
            print(f"[{index}/{len(candidates)}] skipped: {candidate['source_page']} ({exc})")

    save_manifest(rows)
    print(f"Done: added={added}, existing/duplicate={skipped}, failed={failed}, total_manifest={len(rows)}")
    print(f"Images: {OUTPUT_DIR}")
    print(f"Sources: {CSV_MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
