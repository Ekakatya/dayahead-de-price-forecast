"""Compare saved model versions side by side, on the hours they all share.

Usage:
    python scripts/compare_versions.py                      # all versions of the registry
    python scripts/compare_versions.py v02_conformal v03_asinh
"""

import argparse

from dayahead.experiments import compare_versions, load_registry

parser = argparse.ArgumentParser(description="Compare saved model versions.")
parser.add_argument("versions", nargs="*", help="versions to compare (default: all)")
args = parser.parse_args()

versions = args.versions or list(load_registry()["version"])
table = compare_versions(versions)
print(table.round(3).to_string())
print("\nrMAE is relative to naive; cover50 / cover90 should be close to 0.50 / 0.90.")
