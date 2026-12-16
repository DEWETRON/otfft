#!/usr/bin/env python3
"""Download and verify the otfft_c library for this machine from a release (issue #112, decision D80).

Reads only manifest.json: it picks the entries whose "os" and "arch" match this machine, never parses a
file name, and checks the SHA-256 and size of every file before it keeps it. Python 3.8+, standard library only.

  otfft_fetch.py --tag v11.5.0-bench2 --out lib/            library, licence and runtime files
  otfft_fetch.py --tag v11.5.0-bench2 --out lib/ --symbols  and the debug symbols
  otfft_fetch.py --tag ... --expect-abi 1                   fail if the ABI version differs

Files are saved under their "install_name" (otfft_c.dll, libotfft_c.so, libotfft_c.dylib), next to a copy of the
manifest entries in `otfft_c.fetched.json`. On macOS keep libomp.dylib next to the library: it looks for it there. Pre-releases are not "latest" on GitHub, so a tag is required.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import urllib.request

DEFAULT_REPO = "DEWETRON/otfft"


def this_machine():
    system = {"windows": "windows", "linux": "linux", "darwin": "macos"}.get(platform.system().lower(),
                                                                              platform.system().lower())
    machine = platform.machine().lower()
    arch = {"amd64": "x86_64", "x86_64": "x86_64", "x64": "x86_64",
            "arm64": "aarch64", "aarch64": "aarch64"}.get(machine, machine)
    return system, arch


def read(url):
    req = urllib.request.Request(url, headers={"User-Agent": "otfft_fetch"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default=DEFAULT_REPO, help="GitHub owner/name (default %(default)s)")
    p.add_argument("--tag", required=True, help="release tag")
    p.add_argument("--out", required=True, help="directory to put the files in")
    p.add_argument("--symbols", action="store_true", help="also fetch the debug symbols")
    p.add_argument("--expect-abi", type=int, help="fail if the library's ABI version is not this")
    p.add_argument("--os", dest="os_name", help="override the detected operating system (windows, linux, macos)")
    p.add_argument("--arch", help="override the detected architecture (x86_64, aarch64)")
    p.add_argument("--base-url", help="replace https://github.com/REPO/releases/download/TAG (tests, mirrors)")
    a = p.parse_args(argv)

    os_name, arch = this_machine()
    os_name, arch = a.os_name or os_name, a.arch or arch
    base = (a.base_url or f"https://github.com/{a.repo}/releases/download/{a.tag}").rstrip("/")

    manifest = json.loads(read(f"{base}/manifest.json"))
    if manifest.get("schema") != 1:
        sys.exit(f"manifest schema {manifest.get('schema')} is not supported by this script (it knows 1)")
    files = manifest["files"]
    mine = [f for f in files if f["os"] == os_name and f["arch"] == arch]
    libs = [f for f in mine if f["role"] == "library"]
    if not libs:
        have = sorted({f"{f['os']}-{f['arch']}" for f in files if f["role"] == "library"})
        sys.exit(f"no library for {os_name}-{arch} in release {manifest.get('tag')}; it has: {', '.join(have)}")
    lib = libs[0]
    if a.expect_abi is not None and lib["abi_version"] != a.expect_abi:
        sys.exit(f"ABI version is {lib['abi_version']}, expected {a.expect_abi}")

    wanted = [f for f in mine if f["role"] in ("library", "runtime") and f["target"] == lib["target"]]
    if a.symbols:
        wanted += [f for f in mine if f["role"] == "symbols" and f["target"] == lib["target"]]
    wanted += [f for f in files if f["role"] == "license" and f["target"] in ("all", lib["target"])]

    os.makedirs(a.out, exist_ok=True)
    for f in wanted:
        data = read(f"{base}/{f['name']}")
        digest = hashlib.sha256(data).hexdigest()
        if digest != f["sha256"] or len(data) != f["size"]:
            sys.exit(f"{f['name']}: checksum or size does not match the manifest, nothing kept")
        dst = os.path.join(a.out, f["install_name"])
        with open(dst + ".part", "wb") as out:
            out.write(data)
        os.replace(dst + ".part", dst)
        print(f"{dst}  ({f['role']}, sha256 {digest[:12]}...)")
    with open(os.path.join(a.out, "otfft_c.fetched.json"), "w") as out:
        json.dump({"tag": manifest.get("tag"), "library_version": manifest["library_version"],
                   "abi_version": manifest["abi_version"], "git_commit": manifest["git_commit"],
                   "files": wanted}, out, indent=2)
    print(f"{os_name}-{arch}: OTFFT {lib['library_version']}, ABI {lib['abi_version']}, "
          f"backends {','.join(lib['backends'])}, built with {lib['compiler']}"
          + (f", needs macOS {lib['min_os']} or newer" if "min_os" in lib else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
