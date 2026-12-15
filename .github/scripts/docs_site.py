# Copyright (C) 2026 Jørgen S. Dokken
#
# This file is part of scifem
#
# SPDX-License-Identifier:    MIT
"""Put the documentation web page together from the HTML of each version.

The web page has a folder per version: ``main`` (built against DOLFINx nightly), ``stable`` (the
newest release that was built) and one per older minor release from ``oldest`` in
.github/docs-versions.toml (e.g. ``v0.27``), filled by its newest tag. ``main`` and ``stable`` are
persistent links to the development version and the newest release. The newest release's own
folder only has redirects to ``stable``, so it isn't published twice, and its links keep working
once a newer release takes over ``stable``. The root of the web page, and every page from before
the web page had versions, leads to ``main``; ``404.html`` sends any other file there too. The
versions are listed in ``versions.json``, which the version switcher reads.

Each version is built once, and its HTML is kept as ``docs-<name>-<commit>.tar.gz`` in the
``docs-archive`` release, so that a push to main only builds main. A version is only built if its
tests pass and every demo runs, so a tarball is only uploaded for a version that works. A version
that fails keeps the build of an earlier commit of it. A tag that failed to install, test or build
is marked as such in the archive, ``docs-<tag>-<commit>.failed``, and isn't built again until the
mark is deleted.

Subcommands, in the order the deploy workflow uses them:

- ``archived``: list what is in the archive.
- ``plan``: what to build, from the tags and what is in the archive.
- ``assemble``: unpack each version, write ``versions.json``, the redirects and ``404.html``.
- ``inject``: add the version switcher to every page.

The archive keeps the tarballs and marks the web page was last put together from, and nothing
else.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import tarfile
import time
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / ".github" / "docs-versions.toml"
SWITCHER = REPO / ".github" / "docs" / "version-switcher.js"

ARCHIVE = "docs-archive"
MAIN = "main"
STABLE = "stable"
# Release tags, e.g. v0.27.1 or v0.27.1.post0, and the archived tarball of a build
TAG = re.compile(r"^v(\d+)\.(\d+)\.(\d+)(?:\.post(\d+))?$")
ASSET = re.compile(r"^docs-(main|v[^-]+)-[0-9a-f]{8}\.tar\.gz$")

# Where the version switcher is put in the web page, and how a page refers to it
SWITCHER_PATH = "_versions/version-switcher.js"
MARKER = b"<!-- scifem-version-switcher -->"
# Hides the second search bar that sphinx-book-theme >= 1.3 shows in builds from before
# `navbar_persistent: []` was set in _config.yml (v0.27.1 and older), as a style so it doesn't flash
FIXES = b"<style>#pst-header .navbar-persistent--container{display:none}</style>"
# The page's own <head> comes first; later ones are inside embedded documents, such as the
# escaped viewer page in the widget state of a pyvista plot
HEAD = re.compile(rb"<head(?:\s[^>]*)?>", re.IGNORECASE)


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], check=True, capture_output=True, text=True, cwd=REPO
    ).stdout


def tags() -> dict[str, str]:
    """The tags of the repository on GitHub, and the commit each points to."""
    commits: dict[str, str] = {}
    for line in git("ls-remote", "--tags", "origin").splitlines():
        sha, ref = line.split()
        name = ref.removeprefix("refs/tags/")
        if name.endswith("^{}"):
            # The commit an annotated tag points to
            commits[name[:-3]] = sha
        else:
            commits.setdefault(name, sha)
    return commits


def version(tag: str) -> tuple[int, int, int, int] | None:
    """``(major, minor, patch, post)`` of a release tag, with ``post`` -1 if there is none."""
    match = TAG.match(tag)
    if match is None:
        return None
    major, minor, patch = (int(g) for g in match.groups()[:3])
    return (major, minor, patch, -1 if match.group(4) is None else int(match.group(4)))


def asset(name: str, sha: str) -> str:
    """The archived tarball of a build of ``name`` (main or a tag) at commit ``sha``."""
    return f"docs-{name}-{sha[:8]}.tar.gz"


def failed(tarball: str) -> str:
    """The mark in the archive of a build that failed."""
    return tarball.removesuffix(".tar.gz") + ".failed"


def read_archived(path: Path) -> dict[str, str]:
    """What is in the archive, and when each was uploaded."""
    return dict(line.split("\t") for line in path.read_text().splitlines() if line)


def releases(config: dict, commits: dict[str, str]) -> list[dict]:
    """One slot per minor release from ``oldest`` on, newest first, with its newest tag."""
    oldest = tuple(int(i) for i in config["oldest"].split("."))
    newest: dict[tuple[int, int], tuple[tuple[int, ...], str]] = {}
    for name in commits:
        v = version(name)
        if v is not None and v[:2] >= oldest and v > newest.get(v[:2], ((), ""))[0]:
            newest[v[:2]] = (v, name)

    slots = []
    images = config.get("images", {})
    for (major, minor), (_, name) in sorted(newest.items(), reverse=True):
        sha = commits[name]
        slots.append(
            {
                "label": f"v{major}.{minor}",
                "name": name,
                "ref": sha,
                "image": images.get(f"{major}.{minor}", config["image"]),
                "asset": asset(name, sha),
            }
        )
    return slots


def write_outputs(**outputs: str):
    if path := os.environ.get("GITHUB_OUTPUT"):
        with open(path, "a") as f:
            f.writelines(f"{key}={value}\n" for key, value in outputs.items())


def list_archive(args: argparse.Namespace):
    """Write what is in the archive, and when each was uploaded."""
    # The REST API, unlike `gh release view`, tells a missing release from any other error
    result = subprocess.run(
        ["gh", "api", f"repos/{{owner}}/{{repo}}/releases/tags/{ARCHIVE}"]
        + ["--jq", ".assets[] | [.name, .updated_at] | @tsv"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 0:
        args.out.write_text(result.stdout)
    elif "(HTTP 404)" in result.stderr:
        print(f"There is no {ARCHIVE} release yet")
        args.out.write_text("")
    else:
        raise SystemExit(f"Couldn't list the {ARCHIVE} release: {result.stderr}")


def plan(args: argparse.Namespace):
    """Write the plan, and the build matrix to $GITHUB_OUTPUT: main at this commit and the
    releases that are neither archived nor marked as failed."""
    config = tomllib.loads(CONFIG.read_text())
    archived = read_archived(args.archived)
    head = git("rev-parse", "HEAD").strip()
    main = {
        "label": MAIN,
        "name": "main (nightly)",
        "ref": head,
        "image": config["nightly_image"],
        "asset": asset(MAIN, head),
    }
    slots = releases(config, tags())

    # A new tag doesn't change main, so it only needs building if this commit of it isn't built
    build = [] if args.tag and main["asset"] in archived else [main]
    for slot in slots:
        if failed(slot["asset"]) in archived:
            print(
                f"::notice::{slot['name']} failed before. Delete "
                f"{failed(slot['asset'])} from the {ARCHIVE} release to try again"
            )
        elif slot["asset"] not in archived:
            build.append(slot)
    for job in build:
        print(f"Building {job['label']} ({job['name']}) in {job['image']}")
    args.out.write_text(
        json.dumps(
            {"main": main, "releases": slots, "build": [j["asset"] for j in build]}, indent=2
        )
    )
    # GitHub fails a job with an empty matrix
    write_outputs(matrix=json.dumps({"include": build}), build="true" if build else "false")


def older(slot: dict, archived: dict[str, str]) -> list[str]:
    """Archived tarballs of earlier commits of the slot, newest first.

    Ordered by tag, and for main, whose tarballs carry nothing else to order them by, by upload
    time.
    """
    found = {}
    for tarball, uploaded in archived.items():
        match = ASSET.match(tarball)
        if match is None or tarball == slot["asset"]:
            continue
        if match.group(1) == slot["label"] == MAIN:
            found[tarball] = ((), uploaded)
        elif (v := version(match.group(1))) and f"v{v[0]}.{v[1]}" == slot["label"]:
            found[tarball] = (v, uploaded)
    return sorted(found, key=found.get, reverse=True)


def fetch(tarball: str, fresh: Path, archived: dict[str, str]) -> Path | None:
    """The tarball, built in this run or else from the archive, or None.

    A tarball in the archive that can't be downloaded stops the deploy, rather than being left
    out of the web page and then removed from the archive.
    """
    path = fresh / tarball
    if path.exists():
        return path
    if tarball not in archived:
        return None
    download = ["gh", "release", "download", ARCHIVE, "--pattern", tarball]
    download += ["--dir", str(fresh), "--clobber"]
    for attempt in range(3):
        if attempt:
            time.sleep(30)
        if subprocess.run(download, check=False).returncode == 0:
            return path
    raise SystemExit(f"Couldn't download {tarball} from the {ARCHIVE} release")


def redirect(page: Path, target: str):
    """A page leading to ``target`` (relative to the page), keeping the query and anchor."""
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(
        "<!DOCTYPE html>\n"
        '<html><head><meta charset="utf-8"><title>Redirecting</title>\n'
        f'<link rel="canonical" href="{target}">\n'
        f'<script>location.replace("{target}" + location.search + location.hash)</script>\n'
        f'<meta http-equiv="refresh" content="0; url={target}">\n'
        f'</head><body><a href="{target}">Redirecting to {target}</a></body></html>\n'
    )


def redirects(site: Path, folder: str, target: str, skip: set[str]):
    """Redirect each page of ``target`` from the same page in ``folder`` ("" for the root),
    leaving out pages under the folders in ``skip``."""
    depth = len(Path(folder).parts)
    for page in (site / target).rglob("*.html"):
        rel = page.relative_to(site / target)
        if rel.parts[0].startswith("_") or rel.parts[0] in skip:
            continue
        up = "../" * (depth + len(rel.parts) - 1)
        redirect(site / folder / rel, f"{up}{target}/{rel.as_posix()}")


def not_found(site: Path, base: str, folders: list[str], moved: dict[str, str]):
    """``404.html``, sending any file of a folder in ``moved`` to its new place.

    E.g. a notebook or picture of the newest release goes to ``stable``, and any path without a
    version to ``main``.
    """
    landing = moved[""]
    site.joinpath("404.html").write_text(f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Page not found</title>
<script>
(() => {{
  const base = {json.dumps(base + "/")};
  const folders = {json.dumps(folders)};
  const moved = {json.dumps(moved)};
  if (!location.pathname.startsWith(base)) return;
  const rest = location.pathname.slice(base.length);
  const [first, ...tail] = rest.split("/");
  const to = first !== "" && Object.hasOwn(moved, first)
    ? moved[first] + "/" + tail.join("/")
    : folders.includes(first) ? null : moved[""] + "/" + rest;
  if (to !== null) location.replace(base + to + location.search + location.hash);
}})();
</script></head>
<body><h1>Page not found</h1>
<p>See <a href="{base}/{landing}/">the scifem documentation</a>.</p></body></html>
""")


def assemble(args: argparse.Namespace):
    """Unpack every version into the web page, taking those not built in this run from the
    archive, and write ``versions.json``, the redirects and ``404.html``."""
    site_plan = json.loads(args.plan.read_text())
    archived = read_archived(args.archived)
    args.site.mkdir(parents=True, exist_ok=True)
    args.fresh.mkdir(parents=True, exist_ok=True)

    # A version that failed to build keeps the build of an earlier commit of it, so a broken new
    # tag leaves stable where it was, and a broken nightly leaves main where it was
    built, used = [], []
    for slot in [site_plan["main"], *site_plan["releases"]]:
        if failed(slot["asset"]) in archived:
            used.append(failed(slot["asset"]))
        for tarball in [slot["asset"], *older(slot, archived)]:
            if fetch(tarball, args.fresh, archived) is not None:
                break
        else:
            if slot is site_plan["main"]:
                raise SystemExit("main is neither built nor archived")
            print(f"::warning::No build of {slot['name']}, leaving {slot['label']} out")
            continue
        if tarball != slot["asset"]:
            print(f"::warning::No build of {slot['name']} at {slot['ref']}, using {tarball}")
            if slot is not site_plan["main"]:
                slot = slot | {"name": ASSET.match(tarball).group(1)}
        built.append(slot | {"asset": tarball})
        used.append(tarball)
    if args.used:
        args.used.write_text("\n".join(used) + "\n")

    main, released = built[0], built[1:]
    entries = [{"name": main["name"], "version": main["label"]}]
    folders = {main["label"]: main}
    for v in released:
        entries.append({"name": v["name"], "version": v["label"]})
        folders[v["label"]] = v
    moved = {"": MAIN}
    if released:
        # The newest release is published as stable, and its own folder redirects there
        newest = released[0]
        del folders[newest["label"]]
        folders[STABLE] = newest
        entries[1]["folder"] = STABLE
        stable = {"name": f"{STABLE} ({newest['name']})", "version": STABLE}
        entries.insert(0, stable | {"release": newest["label"]})
        moved[newest["label"]] = STABLE
    (args.site / "versions.json").write_text(json.dumps(entries, indent=2) + "\n")

    for folder, v in folders.items():
        with tarfile.open(args.fresh / v["asset"]) as t:
            t.extractall(args.site / folder, filter="data")
    names = {e["version"] for e in entries}
    # The pages from before the web page had versions: <page>.html -> main/<page>.html
    redirects(args.site, "", MAIN, names)
    redirect(args.site / "index.html", f"{MAIN}/")
    for folder, target in moved.items():
        if folder:
            redirects(args.site, folder, target, set())
    if args.base_path is not None:
        not_found(args.site, args.base_path.rstrip("/"), sorted(names), moved)

    for e in entries:
        print(f"{e['version']}: {e['name']}")


def inject(args: argparse.Namespace):
    """Add the version switcher to every page of every version."""
    target = args.site / SWITCHER_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(SWITCHER, target)

    entries = json.loads((args.site / "versions.json").read_text())
    count = 0
    for folder in {e.get("folder", e["version"]) for e in entries}:
        for page in (args.site / folder).rglob("*.html"):
            html = page.read_bytes()
            head = HEAD.search(html)
            if MARKER in html or head is None:
                continue
            depth = len(page.relative_to(args.site).parts) - 1
            src = "../" * depth + SWITCHER_PATH
            tag = MARKER + FIXES + f'<script defer src="{src}"></script>'.encode()
            page.write_bytes(html[: head.end()] + tag + html[head.end() :])
            count += 1
    print(f"Added the version switcher to {count} pages")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(required=True)
    archived_list = {"type": Path, "default": Path("archived.txt")}
    archived = archived_list | {"help": "What is archived, as written by `archived`"}
    site_plan = {"type": Path, "default": Path("plan.json"), "help": "The plan"}

    p = commands.add_parser("archived", help=list_archive.__doc__)
    p.add_argument("--out", **archived_list)
    p.set_defaults(func=list_archive)

    p = commands.add_parser("plan", help=plan.__doc__)
    p.add_argument("--archived", **archived)
    p.add_argument("--out", **site_plan)
    p.add_argument("--tag", help="The tag the run is for: main isn't built again if archived")
    p.set_defaults(func=plan)

    p = commands.add_parser("assemble", help=assemble.__doc__)
    p.add_argument("--plan", **site_plan)
    p.add_argument("--archived", **archived)
    p.add_argument("--used", type=Path, help="Where to write what the web page used")
    p.add_argument("--base-path", help="Path of the web page on its host, for 404.html")
    p.add_argument("fresh", type=Path, help="Folder with the tarballs built in this run")
    p.add_argument("site", type=Path, help="Where to put the web page")
    p.set_defaults(func=assemble)

    p = commands.add_parser("inject", help=inject.__doc__)
    p.add_argument("site", type=Path)
    p.set_defaults(func=inject)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
