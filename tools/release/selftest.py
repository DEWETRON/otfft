#!/usr/bin/env python3
"""Self test of release_tool.py and otfft_fetch.py without a network (run by the release workflow).

Needs a built otfft_c library: selftest.py BUILD_DIR SOURCE_DIR OS ARCH
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

here = os.path.dirname(os.path.abspath(__file__))
build, source, os_name, arch = sys.argv[1:5]
target = f"{os_name}-{arch}"
py = sys.executable


def run(*args, expect_fail=False):
    r = subprocess.run([py, *args], capture_output=True, text=True)
    if (r.returncode != 0) != expect_fail:
        sys.exit(f"selftest: {args} exit {r.returncode}\n{r.stdout}{r.stderr}")
    return r


tmp = tempfile.mkdtemp()
try:
    pkg, rel, got = (os.path.join(tmp, n) for n in ("pkg", "rel", "got"))
    run(os.path.join(here, "release_tool.py"), "package", "--build-dir", build, "--source-dir", source,
        "--os", os_name, "--arch", arch, "--target", target, "--commit", "0" * 40, "--out", pkg)
    run(os.path.join(here, "release_tool.py"), "manifest", "--assets", pkg, "--license",
        os.path.join(source, "NOTICE"), "--tag", "vTEST", "--prerelease", "--out", rel,
        "--notes", os.path.join(tmp, "notes", "runtime.md"))
    notes = open(os.path.join(tmp, "notes", "runtime.md"), encoding="utf-8").read()
    assert "Runtime needed" in notes and target in notes, notes   # the release page names the runtime (D88)
    m = json.load(open(os.path.join(rel, "manifest.json")))
    assert m["files"] and m["prerelease"] is True and m["abi_version"] >= 1, m
    for f in m["files"]:
        assert hashlib.sha256(open(os.path.join(rel, f["name"]), "rb").read()).hexdigest() == f["sha256"]
        for key in ("name", "role", "os", "arch", "library_version", "abi_version", "backends", "compiler",
                    "git_commit", "sha256"):
            assert key in f, (key, f)
    cfg = open(os.path.join(source, "inc", "otfft_config.h"), encoding="utf-8").read()
    for f in (x for x in m["files"] if x["role"] == "library"):   # the backends of the file are those the build was configured with
        assert ("avx512" in f["backends"]) == ("#define OTFFT_WITH_AVX512" in cfg), f
        assert ("avx512_cpu_flags" in f) == ("avx512" in f["backends"]), f
    sums = open(os.path.join(rel, "SHA256SUMS")).read().splitlines()
    assert len(sums) == len(m["files"]) + 1, sums

    base = "file:///" + rel.replace("\\", "/").lstrip("/")
    fetch = os.path.join(here, "otfft_fetch.py")
    r = run(fetch, "--tag", "vTEST", "--base-url", base, "--os", os_name, "--arch", arch, "--out", got,
            "--expect-abi", str(m["abi_version"]))
    lib = next(f for f in m["files"] if f["role"] == "library")
    assert open(os.path.join(got, lib["install_name"]), "rb").read() == open(os.path.join(rel, lib["name"]), "rb").read()
    assert os.path.exists(os.path.join(got, "LICENSE.txt"))
    if os_name == "macos":                                          # its OpenMP runtime comes with it, and its licence
        assert lib["requires"] == ["libomp.dylib"] and lib["min_os"], lib
        for name in ("libomp.dylib", "LICENSE-libomp.txt"):
            assert os.path.exists(os.path.join(got, name)), name
        needs = subprocess.run(["otool", "-L", *(os.path.join(got, n) for n in (lib["install_name"], "libomp.dylib"))],
                               capture_output=True, text=True, check=True).stdout
        for line in needs.splitlines():
            assert not line.startswith("\t") or line.strip().startswith(("/usr/lib/", "@loader_path/", "@rpath/")), needs
    r = run(os.path.join(here, "loadtest.py"), os.path.abspath(os.path.join(got, lib["install_name"])),
            *(lib["backends"] if os_name == "macos" else []))       # the downloaded library works
    print(r.stdout.strip())
    run(fetch, "--tag", "vTEST", "--base-url", base, "--os", os_name, "--arch", "riscv64", "--out", got + "2",
        expect_fail=True)                                           # no such target: fails and says so
    run(fetch, "--tag", "vTEST", "--base-url", base, "--os", os_name, "--arch", arch, "--out", got + "3",
        "--expect-abi", "999", expect_fail=True)                    # wrong ABI
    with open(os.path.join(rel, lib["name"]), "ab") as f:           # a damaged download is refused
        f.write(b"x")
    run(fetch, "--tag", "vTEST", "--base-url", base, "--os", os_name, "--arch", arch, "--out", got + "4",
        expect_fail=True)
    assert not os.path.exists(os.path.join(got + "4", lib["install_name"]))
    print("release tools selftest: ok")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
