"""
Copy a folder tree, keeping only .txt and .csv files.

The folder structure (sub-folders) is reproduced exactly in the destination,
but only files with the allowed extensions are copied.

Usage:
    python copy_txt_csv.py SOURCE_FOLDER DESTINATION_FOLDER
    python copy_txt_csv.py SOURCE_FOLDER DESTINATION_FOLDER --skip-empty
"""

import argparse
import shutil
from pathlib import Path

# ---- EDIT THESE when running from Spyder (just press F5) ----
SOURCE_FOLDER = r"results_R1"
DESTINATION_FOLDER = r"results_R1p"
SKIP_EMPTY_FOLDERS = True
# -------------------------------------------------------------

ALLOWED_EXTENSIONS = {".txt", ".csv"}


def copy_filtered_tree(source, destination, extensions=ALLOWED_EXTENSIONS, skip_empty=False):
    source = Path(source).resolve()
    destination = Path(destination).resolve()

    if not source.is_dir():
        raise NotADirectoryError(f"Source folder not found: {source}")
    if destination == source or source in destination.parents:
        raise ValueError("Destination must not be inside the source folder.")

    extensions = {ext.lower() for ext in extensions}
    copied = 0

    # Recreate every sub-folder (unless skip_empty is set)
    if not skip_empty:
        destination.mkdir(parents=True, exist_ok=True)
        for folder in source.rglob("*"):
            if folder.is_dir():
                (destination / folder.relative_to(source)).mkdir(parents=True, exist_ok=True)

    # Copy only the wanted files, keeping their relative path
    for file in source.rglob("*"):
        if file.is_file() and file.suffix.lower() in extensions:
            target = destination / file.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, target)  # copy2 also keeps timestamps
            copied += 1
            print(f"Copied: {file.relative_to(source)}")

    print(f"\nDone: {copied} file(s) copied to {destination}")
    return copied


def main():
    parser = argparse.ArgumentParser(description="Copy a folder tree keeping only .txt and .csv files.")
    parser.add_argument("source", nargs="?", default=SOURCE_FOLDER, help="Folder to copy from")
    parser.add_argument("destination", nargs="?", default=DESTINATION_FOLDER, help="Folder to copy to")
    parser.add_argument("--skip-empty", action="store_true", default=SKIP_EMPTY_FOLDERS,
                        help="Do not create folders that end up with no .txt/.csv files")
    args, _ = parser.parse_known_args()  # ignore extra args Spyder/IPython may add

    copy_filtered_tree(args.source, args.destination, skip_empty=args.skip_empty)


if __name__ == "__main__":
    main()