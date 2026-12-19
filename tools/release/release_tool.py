#!/usr/bin/env python3
"""Release helper for the otfft_c shared library (issue #112, decision D80). Python 3.8+, standard library only.

  package   one build job: copy the library (and its debug symbols) from a build directory under
            stable names, ask the library for its version and ABI, and write a fragment of the
            manifest.
  manifest  the publish job: merge the fragments of all build jobs, add the licence, write
            manifest.json and SHA256SUMS.

The manifest says everything a client needs (see otfft_fetch.py): it never has to parse a file name.
"""
import argparse
import ctypes
import glob
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys

LIBRARY = "otfft_c"
SCHEMA = 1


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def asset_names(os_name, target):
    """(library asset, install name, symbols asset, symbols install name) for a platform."""
    if os_name == "windows":
        return (f"{LIBRARY}-{target}.dll", f"{LIBRARY}.dll", f"{LIBRARY}-{target}.pdb", f"{LIBRARY}.pdb")
    if os_name == "linux":
        return (f"lib{LIBRARY}-{target}.so", f"lib{LIBRARY}.so", None, None)
    if os_name == "macos":
        return (f"lib{LIBRARY}-{target}.dylib", f"lib{LIBRARY}.dylib", f"lib{LIBRARY}-{target}.dSYM.zip", None)
    raise SystemExit(f"unknown os {os_name}")


def find_library(build_dir, os_name):
    names = {"windows": f"{LIBRARY}.dll", "linux": f"lib{LIBRARY}.so", "macos": f"lib{LIBRARY}.dylib"}
    for pattern in (f"Release/{names[os_name]}", f"**/{names[os_name]}"):
        hits = glob.glob(os.path.join(build_dir, pattern), recursive=True)
        if hits:
            return hits[0]
    raise SystemExit(f"{names[os_name]} not found under {build_dir}")


def library_info(path):
    """Version and ABI version, asked of the library itself (so they cannot disagree with it)."""
    if os.name == "nt":
        os.add_dll_directory(os.path.dirname(os.path.abspath(path)))
    lib = ctypes.CDLL(os.path.abspath(path))
    lib.otfft_c_version.restype = ctypes.c_char_p
    lib.otfft_c_abi_version.restype = ctypes.c_int
    return lib.otfft_c_version().decode("ascii"), int(lib.otfft_c_abi_version())


# CPU features the AVX-512 backend needs, and the operating system must save the ZMM and opmask registers
AVX512_CPU_FLAGS = ("avx2", "fma", "avx512f", "avx512dq", "avx512vl")


def compiled_backends(source_dir):
    """Backends built into the library, from the generated inc/otfft_config.h."""
    path = os.path.join(source_dir, "inc", "otfft_config.h")
    text = open(path, encoding="utf-8").read()
    found = set(re.findall(r"^#define\s+OTFFT_WITH_(SSE2|AVX2|AVX512|AVX|NEON)\b", text, re.M))
    return [b.lower() for b in ("SSE2", "AVX", "AVX2", "AVX512", "NEON") if b in found]


def compiler_name(build_dir):
    for path in glob.glob(os.path.join(build_dir, "CMakeFiles", "*", "CMakeCXXCompiler.cmake")):
        text = open(path, encoding="utf-8").read()
        cid = re.search(r'set\(CMAKE_CXX_COMPILER_ID "([^"]*)"', text)
        ver = re.search(r'set\(CMAKE_CXX_COMPILER_VERSION "([^"]*)"', text)
        if cid:
            return f"{cid.group(1)} {ver.group(1) if ver else ''}".strip()
    return "unknown"


def pe_imports(path):
    """Names of the DLLs a PE file imports."""
    d = open(path, "rb").read()
    pe = struct.unpack_from("<I", d, 0x3C)[0]
    nsec = struct.unpack_from("<H", d, pe + 6)[0]
    opt = pe + 24
    osz = struct.unpack_from("<H", d, pe + 20)[0]
    dd = opt + (112 if struct.unpack_from("<H", d, opt)[0] == 0x20B else 96)
    rva = struct.unpack_from("<I", d, dd + 8)[0]  # import directory is entry 1
    secs = [struct.unpack_from("<8sIIII", d, opt + osz + i * 40) for i in range(nsec)]

    def off(r):
        for _, vs, va, rs, rp in secs:
            if va <= r < va + max(vs, rs):
                return r - va + rp
        raise ValueError("rva outside sections")

    out, p = [], off(rva) if rva else None
    while p is not None:
        name_rva = struct.unpack_from("<I", d, p + 12)[0]
        if name_rva == 0:
            break
        q = off(name_rva)
        out.append(d[q:d.index(b"\0", q)].decode("ascii"))
        p += 20
    return out


def runtime_requires(path, os_name):
    """Libraries the file needs besides the operating system's own (informational)."""
    if os_name == "windows":
        names = pe_imports(path)
        return sorted(n for n in names if not n.lower().startswith(("api-ms-win", "kernel32", "ws2_32", "advapi32")))
    if os_name == "linux":
        try:
            text = subprocess.run(["readelf", "-d", path], capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            return []
        return sorted(re.findall(r"Shared library: \[([^\]]+)\]", text))
    if os_name == "macos":
        return sorted(os.path.basename(n) for n in macho_needs(path) if not n.startswith(MACOS_SYSTEM))
    return []


MACOS_SYSTEM = ("/usr/lib/", "/System/")


def tool_output(*args):
    return subprocess.run(args, capture_output=True, text=True, check=True).stdout


def macho_needs(path):
    """Install names of the libraries a Mach-O library loads (without its own name)."""
    own = tool_output("otool", "-D", path).splitlines()[1:]
    lines = tool_output("otool", "-L", path).splitlines()[1:]
    return [n for n in (line.strip().split(" (")[0] for line in lines) if n not in own]


def macho_min_os(path):
    """The oldest macOS version the file runs on, as [major, minor]."""
    found = re.search(r"\bminos (\d+)\.(\d+)", tool_output("otool", "-l", path))
    if not found:
        raise SystemExit(f"{path}: no minimum macOS version")
    return [int(found.group(1)), int(found.group(2))]


def relocate_macos(library, out_dir, runtime_asset):
    """Make a copied library independent of Homebrew (decision D85): copy the OpenMP runtime it loads to out_dir,
    and let the library look for it next to itself. Returns (path of the runtime in the build system, minimum macOS)."""
    foreign = [n for n in macho_needs(library) if not n.startswith(MACOS_SYSTEM)]
    if len(foreign) != 1 or os.path.basename(foreign[0]) != MACOS_RUNTIME or not os.path.isabs(foreign[0]):
        raise SystemExit(f"{library}: expected one library outside the system, an absolute {MACOS_RUNTIME}, got {foreign}")
    runtime = os.path.join(out_dir, runtime_asset)
    shutil.copyfile(foreign[0], runtime)
    os.chmod(library, 0o755)
    os.chmod(runtime, 0o755)
    subprocess.run(["install_name_tool", "-change", foreign[0], f"@loader_path/{MACOS_RUNTIME}", library], check=True)
    for rpath in re.findall(r"cmd LC_RPATH\n\s*cmdsize \d+\n\s*path (\S+)", tool_output("otool", "-l", library)):
        subprocess.run(["install_name_tool", "-delete_rpath", rpath, library], check=True)
    subprocess.run(["install_name_tool", "-id", f"@rpath/{MACOS_RUNTIME}", runtime], check=True)
    for path in (library, runtime):  # the changes above break the signature, and ARM64 loads nothing unsigned
        subprocess.run(["codesign", "--force", "--sign", "-", path], check=True)
    return foreign[0], max(macho_min_os(library), macho_min_os(runtime))


MACOS_RUNTIME = "libomp.dylib"


def head_commit(source_dir):
    return subprocess.run(["git", "-C", source_dir, "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


def cmd_package(a):
    a.commit = a.commit or head_commit(a.source_dir)
    lib_asset, install, sym_asset, sym_install = asset_names(a.os, a.target)
    os.makedirs(a.out, exist_ok=True)
    src = find_library(a.build_dir, a.os)
    version, abi = library_info(src)
    common = {
        "library_version": version, "abi_version": abi, "os": a.os, "arch": a.arch, "target": a.target,
        "backends": compiled_backends(a.source_dir), "compiler": compiler_name(a.build_dir),
        "git_commit": a.commit,
    }
    if "avx512" in common["backends"]:
        # what a CPU needs for the AVX-512 backend, which AUTO then chooses (docs/spec/factory.md FAC-14, D93)
        common["avx512_cpu_flags"] = list(AVX512_CPU_FLAGS)
    entries = []

    def add(asset, install_name, role, source, **extra):
        dst = os.path.join(a.out, asset)
        if os.path.abspath(source) != os.path.abspath(dst):
            shutil.copyfile(source, dst)
        e = {"name": asset, "install_name": install_name, "role": role, **common, **extra,
             "sha256": sha256(dst), "size": os.path.getsize(dst)}
        entries.append(e)

    if a.os == "macos":
        lib = os.path.join(a.out, lib_asset)
        shutil.copyfile(src, lib)
        runtime_asset = f"libomp-{a.target}.dylib"
        origin, min_os = relocate_macos(lib, a.out, runtime_asset)
        version_dir = re.search(r"/Cellar/libomp/([^/]+)/", os.path.realpath(origin))
        min_os = ".".join(map(str, min_os))
        add(lib_asset, install, "library", lib, requires=runtime_requires(lib, a.os), min_os=min_os)
        add(runtime_asset, MACOS_RUNTIME, "runtime", os.path.join(a.out, runtime_asset), min_os=min_os, backends=[],
            compiler="", origin=f"LLVM OpenMP {version_dir.group(1)} (Homebrew)" if version_dir else "LLVM OpenMP")
        add("LICENSE-libomp.txt", "LICENSE-libomp.txt", "license",
            os.path.join(a.source_dir, "third_party", "libomp", "LICENSE.TXT"), backends=[], compiler="")
    else:
        add(lib_asset, install, "library", src, requires=runtime_requires(src, a.os))
    if sym_asset:
        sym = os.path.splitext(src)[0] + ".pdb" if a.os == "windows" else None
        if sym and os.path.exists(sym):
            add(sym_asset, sym_install, "symbols", sym)
        else:
            print(f"note: no debug symbols found for {src}", file=sys.stderr)
    with open(os.path.join(a.out, f"fragment-{a.target}.json"), "w") as f:
        json.dump(entries, f, indent=2)
    print(f"{a.target}: {lib_asset} version {version} abi {abi} backends {common['backends']} {common['compiler']}")


# What a user has to install for the OpenMP runtime, by operating system (decision D88)
RUNTIME_HELP = {
    "windows": "needs the Microsoft Visual C++ Redistributable 2015-2022 (x64), which holds the OpenMP runtime "
               "`VCOMP140.DLL`; install it with `vc_redist.x64.exe` from Microsoft",
    "linux": "needs the GNU OpenMP runtime `libgomp.so.1` (Debian and Ubuntu: package `libgomp1`) and the C++ runtime "
             "`libstdc++.so.6`; both come with GCC and with most distributions",
    "macos": "brings its OpenMP runtime: save `libomp-*.dylib` (installed as `libomp.dylib`) in the same directory as "
             "the library; nothing else is needed",
}


def release_notes(entries, tag):
    """Text for the release page: which runtime each library needs (issue #113, D88)."""
    lines = [f"## Runtime needed ({tag})", "",
             "The libraries use OpenMP. They do not start without its runtime, even if a plan uses one thread "
             "(`otfft_c_*_create_threads(..., 1, ...)` starts no worker thread, but the library still loads the runtime).", ""]
    for e in (x for x in entries if x["role"] == "library"):
        needs = ", ".join(f"`{n}`" for n in e.get("requires", [])) or "-"
        lines.append(f"* `{e['name']}` ({e['target']}) {RUNTIME_HELP.get(e['os'], '')}. Loads: {needs}.")
    lines += ["", "Threads: a plan follows `OMP_NUM_THREADS` unless it is made with a thread count; transforms shorter "
              "than 2^15 points (complex) or 2^16 (real) run on one thread (docs/spec/complex.md CFFT-11).", ""]
    return "\n".join(lines)


def cmd_manifest(a):
    entries = []
    for path in sorted(glob.glob(os.path.join(a.assets, "**", "fragment-*.json"), recursive=True)):
        entries += json.load(open(path))
    libs = [e for e in entries if e["role"] == "library"]
    if not libs:
        raise SystemExit("no library fragments found")
    for key in ("library_version", "abi_version", "git_commit"):
        if len({e[key] for e in libs}) != 1:
            raise SystemExit(f"the build jobs disagree on {key}: {sorted({str(e[key]) for e in libs})}")
    os.makedirs(a.out, exist_ok=True)
    for e in entries:  # assets of all fragments go flat into the output directory
        src = glob.glob(os.path.join(a.assets, "**", e["name"]), recursive=True)
        if not src:
            raise SystemExit(f"asset {e['name']} listed in a fragment but not found")
        if os.path.abspath(src[0]) != os.path.abspath(os.path.join(a.out, e["name"])):
            shutil.copyfile(src[0], os.path.join(a.out, e["name"]))
        if sha256(os.path.join(a.out, e["name"])) != e["sha256"]:
            raise SystemExit(f"asset {e['name']} changed since it was packaged")
    lic = os.path.join(a.out, "LICENSE.txt")
    with open(lic, "w", encoding="utf-8") as f:
        for part in a.license:
            f.write(open(part, encoding="utf-8").read().rstrip() + "\n\n")
    first = libs[0]
    entries.append({"name": "LICENSE.txt", "install_name": "LICENSE.txt", "role": "license", "target": "all",
                    "os": "all", "arch": "all", "library_version": first["library_version"],
                    "abi_version": first["abi_version"], "backends": [], "compiler": "",
                    "git_commit": first["git_commit"], "sha256": sha256(lic), "size": os.path.getsize(lic)})
    manifest = {"schema": SCHEMA, "library": LIBRARY, "tag": a.tag, "prerelease": a.prerelease,
                "library_version": first["library_version"], "abi_version": first["abi_version"],
                "git_commit": first["git_commit"], "files": entries}
    mpath = os.path.join(a.out, "manifest.json")
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    with open(os.path.join(a.out, "SHA256SUMS"), "w") as f:
        for name in sorted([e["name"] for e in entries] + ["manifest.json"]):
            f.write(f"{sha256(os.path.join(a.out, name))} *{name}\n")
    if a.notes:
        os.makedirs(os.path.dirname(os.path.abspath(a.notes)), exist_ok=True)
        with open(a.notes, "w", encoding="utf-8") as f:
            f.write(release_notes(entries, a.tag))
    print(f"manifest.json: {len(entries)} files, version {first['library_version']}, abi {first['abi_version']}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("package")
    k.add_argument("--build-dir", required=True)
    k.add_argument("--source-dir", default=".")
    k.add_argument("--os", required=True, choices=["windows", "linux", "macos"])
    k.add_argument("--arch", required=True)
    k.add_argument("--target", required=True, help="for example windows-x86_64")
    k.add_argument("--commit", help="git commit of the build (default: HEAD of --source-dir)")
    k.add_argument("--out", required=True)
    k.set_defaults(fn=cmd_package)
    m = sub.add_parser("manifest")
    m.add_argument("--assets", required=True, help="directory with the output of the package steps")
    m.add_argument("--license", required=True, nargs="+", help="files joined into LICENSE.txt")
    m.add_argument("--tag", required=True)
    m.add_argument("--prerelease", action="store_true")
    m.add_argument("--out", required=True)
    m.add_argument("--notes", help="write the text about the runtime needed (for the release page) to this file")
    m.set_defaults(fn=cmd_manifest)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
