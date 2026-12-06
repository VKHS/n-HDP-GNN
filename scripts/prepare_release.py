#!/usr/bin/env python
"""Prepare a release: one version everywhere, the changelog section named, and the release notes.

    python scripts/prepare_release.py set 2.2.0 [--date 2026-12-20]   # pyproject.toml, CITATION.cff, CHANGELOG.md
    python scripts/prepare_release.py check v2.2.0                    # the tag, the files and the changelog agree
    python scripts/prepare_release.py notes v2.2.0 --assets dist/* --missing tuned_final --out notes.md

``set`` writes the version into pyproject.toml and CITATION.cff (with ``date-released``), renames the changelog's
"Unreleased" section to "<version> (<date>)" and opens a new, empty "Unreleased" section above it.  It commits and
tags nothing: commit, then push the tag ``v<version>``; the release workflow does the rest.

``check`` (run by the release workflow) fails unless pyproject.toml and CITATION.cff carry the tag's version and the
changelog has a section for it.

``notes`` writes the release notes: the changelog section, a table of the assets with their sizes and SHA-256, the
bundles that could not be attached (``--missing``), and how to check the files.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERSION = re.compile(r"^\d+\.\d+\.\d+$")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def versions(root: Path) -> dict:
    """The version each file carries (None where it carries none)."""
    py = re.search(r'^version = "([^"]+)"', (root / "pyproject.toml").read_text(), flags=re.M)
    cff = re.search(r"^version: (\S+)", (root / "CITATION.cff").read_text(), flags=re.M)
    return {"pyproject.toml": py.group(1) if py else None, "CITATION.cff": cff.group(1).strip('"') if cff else None}


def changelog_section(root: Path, version: str) -> str | None:
    """The body of the changelog section ``## <version>`` or ``## <version> (<date>)``, or None."""
    text = (root / "CHANGELOG.md").read_text()
    m = re.search(rf"^## {re.escape(version)}(?: \([^)]*\))?\n(.*?)(?=^## |\Z)", text, flags=re.M | re.S)
    return m.group(1).strip() if m else None


def set_version(root: Path, version: str, day: str) -> None:
    if not VERSION.match(version):
        raise SystemExit(f"not a version: {version!r} (expected MAJOR.MINOR.PATCH)")
    py = root / "pyproject.toml"
    py.write_text(re.sub(r'^version = "[^"]+"', f'version = "{version}"', py.read_text(), count=1, flags=re.M))
    cff = root / "CITATION.cff"
    text = re.sub(r"^version: \S+", f"version: {version}", cff.read_text(), count=1, flags=re.M)
    if re.search(r"^date-released: ", text, flags=re.M):
        text = re.sub(r"^date-released: .*$", f'date-released: "{day}"', text, count=1, flags=re.M)
    else:
        text = re.sub(r"^(version: .*)$", rf'\1\ndate-released: "{day}"', text, count=1, flags=re.M)
    cff.write_text(text)
    log = root / "CHANGELOG.md"
    text = log.read_text()
    if f"## {version}" in text:
        raise SystemExit(f"CHANGELOG.md already has a section for {version}")
    if "## Unreleased\n" not in text:
        raise SystemExit("CHANGELOG.md has no '## Unreleased' section to name")
    log.write_text(text.replace("## Unreleased\n", f"## Unreleased\n\n## {version} ({day})\n", 1))


def check(root: Path, tag: str) -> list[str]:
    version = tag[1:] if tag.startswith("v") else tag
    problems = [f"{name} has version {found!r}, the tag says {version!r}"
                for name, found in versions(root).items() if found != version]
    if not changelog_section(root, version):
        problems.append(f"CHANGELOG.md has no section '## {version}' with content")
    return problems


def notes(root: Path, tag: str, assets: list[Path], missing: list[str], repo: str) -> str:
    version = tag[1:] if tag.startswith("v") else tag
    lines = [changelog_section(root, version) or "", "", "## Files", "",
             "| file | bytes | SHA-256 |", "|---|---|---|"]
    lines += [f"| `{a.name}` | {a.stat().st_size} | `{_sha256(a)}` |" for a in sorted(assets, key=lambda p: p.name)]
    lines.append("")
    if missing:
        lines += ["Not attached, because no current bundle of the sweep was found among the reproduce workflow's "
                  "artifacts: " + ", ".join(f"`{m}`" for m in missing) + ".", ""]
    lines += ["## Checking the files", "", "```bash",
              "sha256sum -c SHA256SUMS                         # every file of this release",
              f"pip install nhdp_gnn-{version}-py3-none-any.whl  # or: pip install -e . in a clone of the tag",
              "python -m nhdp_gnn.verify tuned_final-full.zip   # records, scores and models of a bundle", "```", "",
              f"The `verify` workflow of {repo} runs the last command on every `*-full.zip` of a published release.", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("set")
    s.add_argument("version")
    s.add_argument("--date", default=date.today().isoformat())
    c = sub.add_parser("check")
    c.add_argument("tag")
    n = sub.add_parser("notes")
    n.add_argument("tag")
    n.add_argument("--assets", nargs="*", type=Path, default=[])
    n.add_argument("--missing", nargs="*", default=[])
    n.add_argument("--repo", default="VKHS/n-HDP-GNN")
    n.add_argument("--out", type=Path, default=Path("notes.md"))
    ap.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args(argv)
    if args.cmd == "set":
        set_version(args.root, args.version, args.date)
        print(f"version {args.version} ({args.date}) written to pyproject.toml, CITATION.cff and CHANGELOG.md; "
              f"commit, then: git tag -a v{args.version} -m 'n-HDP-GNN {args.version}' && git push origin v{args.version}")
        return 0
    if args.cmd == "check":
        problems = check(args.root, args.tag)
        for p in problems:
            print(f"release check: {p}")
        if not problems:
            print(f"release check: {args.tag} agrees with pyproject.toml, CITATION.cff and CHANGELOG.md")
        return 1 if problems else 0
    args.out.write_text(notes(args.root, args.tag, args.assets, args.missing, args.repo))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
