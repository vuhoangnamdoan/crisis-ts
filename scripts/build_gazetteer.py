"""Download GeoNames and geoBoundaries for the event countries and build the gazetteer (run once).

    python geoalign/scripts/build_gazetteer.py

Countries come from config/event_profiles.yaml. Files already downloaded are reused.
Writes geoalign/raw/gazetteer.sqlite, geoalign/raw/geoboundaries/ and geoalign/raw/MANIFEST.json
(URL, size, sha256, date per file).
"""

import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))      # so "import geoalign" works

from geoalign.store import event_profiles, included_events, require_profile_fields   # noqa: E402
from geoalign.tools import boundaries, gazetteer                                       # noqa: E402
from geoalign.tools.download import RAW_DIR, Manifest                                  # noqa: E402


def main():
    events = included_events()
    require_profile_fields(events, ["countries"])
    prof = event_profiles()
    countries = sorted({c.upper() for e in events for c in prof[e]["countries"]})
    print(f"countries: {', '.join(countries)}")

    manifest = Manifest()
    gdir = gazetteer.download_geonames(countries, RAW_DIR, manifest)
    for cc, c in gazetteer.build(countries, gdir).items():
        print(f"  {cc}: {c['places']:>9,} places  {c['names']:>10,} names")

    iso3 = dict(sqlite3.connect(gazetteer.DB_PATH).execute("SELECT iso2, iso3 FROM countries"))
    for cc in countries:                         # county = ADM2; district = ADM2 or ADM3 (not used in the US)
        for adm in ("ADM2",) if cc == "US" else ("ADM2", "ADM3"):
            path = boundaries.download(iso3[cc], adm, manifest=manifest)
            print(f"  boundaries {iso3[cc]} {adm}: {'ok' if path else 'not available'}")
    print(f"manifest: {manifest.path}")


if __name__ == "__main__":
    main()
