from __future__ import annotations

import getpass
import http.client
import json
import math
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


HERE = Path(__file__).resolve().parent
OUT = HERE / "annual_npp_2014_2017_gms_1km"
OUT.mkdir(parents=True, exist_ok=True)

TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
PROCESS_URL = "https://sh.dataspace.copernicus.eu/api/v1/process"

# Copernicus CLMS NPP 300 m V2, RT6 consolidated collection.
COLLECTION_TYPE = "byoc-c1390928-f7ee-4d50-af81-b0872e0aceff"

# Approximate GMS bounding box, split north/south so each API output remains
# below the Process API maximum image dimension.
TILES = {
    "south": [90.0, 5.0, 112.0, 17.5],
    "north": [90.0, 17.5, 112.0, 30.0],
}
YEARS = range(2014, 2018)
TARGET_KM = 1.0


EVALSCRIPT = r"""
//VERSION=3
function setup() {
  return {
    input: [{ bands: ["NPP", "dataMask"] }],
    mosaicking: "ORBIT",
    output: {
      bands: 2,
      sampleType: "FLOAT32"
    }
  };
}

function evaluatePixel(samples, scenes) {
  var annualNpp = 0.0;
  var validDays = 0.0;

  for (var i = 0; i < samples.length; i++) {
    var sample = samples[i];
    if (sample.dataMask === 1 && isFinite(sample.NPP) && sample.NPP >= 0) {
      var date = new Date(scenes.orbits[i].dateFrom);
      var day = date.getUTCDate();
      var daysInPeriod = 10;

      // CLMS ten-daily periods are dekads. The third dekad covers day 21
      // through the final day of the month.
      if (day >= 21) {
        var year = date.getUTCFullYear();
        var month = date.getUTCMonth();
        var daysInMonth = new Date(Date.UTC(year, month + 1, 0)).getUTCDate();
        daysInPeriod = daysInMonth - 20;
      }

      annualNpp += sample.NPP * daysInPeriod;
      validDays += daysInPeriod;
    }
  }

  return [annualNpp, validDays];
}
"""


def output_size(bbox: list[float]) -> tuple[int, int]:
    west, south, east, north = bbox
    mid_lat = (south + north) / 2
    width_km = (east - west) * 111.32 * math.cos(math.radians(mid_lat))
    height_km = (north - south) * 110.574
    return math.ceil(width_km / TARGET_KM), math.ceil(height_km / TARGET_KM)


def token_request(data: dict[str, str]) -> dict:
    request = urllib.request.Request(
        TOKEN_URL,
        data=urllib.parse.urlencode(data).encode("utf-8"),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Login/token refresh failed ({exc.code}): {detail[:500]}") from exc

    result["obtained_at"] = time.time()
    return result


def get_token() -> dict:
    print("Copernicus Data Space API login")
    username = input("Username/email: ").strip()
    password = getpass.getpass("Password (hidden): ")
    totp = input("2FA code, or press Enter if not enabled: ").strip()

    data = {
        "client_id": "cdse-public",
        "username": username,
        "password": password,
        "grant_type": "password",
    }
    if totp:
        data["totp"] = totp

    return token_request(data)


def access_token(auth: dict) -> str:
    expires_at = auth["obtained_at"] + auth.get("expires_in", 600)
    if time.time() < expires_at - 60:
        return auth["access_token"]

    print("Refreshing access token ...")
    refreshed = token_request(
        {
            "client_id": "cdse-public",
            "grant_type": "refresh_token",
            "refresh_token": auth["refresh_token"],
        }
    )
    auth.clear()
    auth.update(refreshed)
    return auth["access_token"]


def request_body(year: int, bbox: list[float]) -> dict:
    width, height = output_size(bbox)
    if width > 2500 or height > 2500:
        raise ValueError(f"Output too large: {width} x {height}")
    return {
        "input": {
            "bounds": {
                "bbox": bbox,
                "properties": {"crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84"},
            },
            "data": [
                {
                    "type": COLLECTION_TYPE,
                    "dataFilter": {
                        "timeRange": {
                            "from": f"{year}-01-01T00:00:00Z",
                            "to": f"{year}-12-31T23:59:59Z",
                        }
                    },
                }
            ],
        },
        "output": {
            "width": width,
            "height": height,
            "responses": [
                {
                    "identifier": "default",
                    "format": {"type": "image/tiff"},
                }
            ],
        },
        "evalscript": EVALSCRIPT,
    }


def download(auth: dict, year: int, tile_name: str, bbox: list[float]) -> Path:
    dest = OUT / f"CLMS_NPP_V2_annual_{year}_GMS_{tile_name}_1km.tif"
    if dest.exists() and dest.stat().st_size > 10_000:
        print(f"Already downloaded: {dest.name}")
        return dest

    body = request_body(year, bbox)
    width = body["output"]["width"]
    height = body["output"]["height"]
    print(f"Downloading {year} {tile_name}: {width} x {height} pixels ...")

    retry_delays = [10, 20, 40, 80, 120]
    for attempt in range(1, len(retry_delays) + 2):
        token = access_token(auth)
        request = urllib.request.Request(
            PROCESS_URL,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Accept": "image/tiff",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=900) as response:
                content = response.read()
            if not content.startswith((b"II*\x00", b"MM\x00*")):
                raise RuntimeError("Server response is not a valid GeoTIFF")

            temp = dest.with_suffix(".tif.part")
            temp.write_bytes(content)
            temp.replace(dest)
            print(f"Saved: {dest} ({dest.stat().st_size / 1024 / 1024:.1f} MB)")
            return dest
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            if exc.code == 401 and attempt <= len(retry_delays):
                auth["obtained_at"] = 0
                message = f"access token expired ({exc.code})"
            elif exc.code in {408, 429, 500, 502, 503, 504} and attempt <= len(retry_delays):
                message = f"temporary server error ({exc.code})"
            else:
                raise RuntimeError(
                    f"Download failed for {year} {tile_name} ({exc.code}): {detail[:1000]}"
                ) from exc
        except (
            http.client.IncompleteRead,
            TimeoutError,
            socket.timeout,
            urllib.error.URLError,
            ConnectionError,
        ) as exc:
            if attempt > len(retry_delays):
                raise RuntimeError(
                    f"Download repeatedly interrupted for {year} {tile_name}: {exc}"
                ) from exc
            message = f"connection interrupted: {exc}"

        delay = retry_delays[attempt - 1]
        print(f"Retry {attempt}/{len(retry_delays)} after {delay}s ({message}) ...")
        time.sleep(delay)

    raise RuntimeError(f"Download failed for {year} {tile_name}")


def main() -> None:
    auth = get_token()
    created = []
    for year in YEARS:
        for tile_name, bbox in TILES.items():
            created.append(str(download(auth, year, tile_name, bbox)))
            time.sleep(1)

    metadata = {
        "product": "Copernicus CLMS NPP 300 m V2, RT6 consolidated",
        "collection_type": COLLECTION_TYPE,
        "source_units": "g C m-2 day-1",
        "output_band_1": "annual NPP sum, g C m-2 yr-1",
        "output_band_2": "number of valid days contributing to annual sum",
        "output_resolution": "approximately 1 km",
        "bbox": [90.0, 5.0, 112.0, 30.0],
        "years": list(YEARS),
        "files": created,
        "source_documentation": "https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/clms/bio-geophysical-parameters/vegetation/net-gross-primary-production/npp_global_300m_10daily_v2.html",
    }
    (OUT / "download_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nDownload complete.")
    print(f"Output folder: {OUT}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nCancelled.")
        sys.exit(1)
    except Exception as exc:
        print(f"\nERROR: {exc}")
        input("Press Enter to close...")
        sys.exit(1)
