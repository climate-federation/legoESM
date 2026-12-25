"""Write the ICON sources of the MACv2-SP oracle build (RULES.md O1, O3; votes D1, D3).

The two scheme modules are compiled WHOLE.  Their kernels are PRIVATE, so each file gets
exactly ONE changed line: the blank line 32, directly after the module's own PUBLIC
statement, becomes a second PUBLIC statement (visibility only, no arithmetic, line numbers
unchanged).  The AES storage module cannot be compiled (it pulls the variable-list
framework), so its type and its four size PARAMETERs are copied byte for byte into an
include file that shims.f90 #includes.  Every source is checked against its pinned sha256
first, and the result is checked to differ from the pinned file in line 32 only.

    python prepare.py <icon root> <out dir>
"""
import hashlib
import pathlib
import sys

PINNED = {  # ICON release-2026.10-public 7de853356c97db40d9f57105c58e72c3bf822cb0
    "src/atm_phy_bcs/mo_bc_aeropt_splumes.f90":
        "78c0a8b42adb4ffa863ee6fbdfe1ecbb60b8a76d252c11fc443949d4821a335a",
    "src/atm_phy_bcs/mo_bc_aeropt_splumes_opt.f90":
        "b1faf0dc25cf197367a837ac38de7d27e5bf233a7c2a236d21125bf09a1c3db1",
    "src/atm_phy_bcs/mo_bc_aeropt_splumes_memory.f90":
        "707f00f43a83628d31907196b9453833d31151e04056c52b9835ed095e18d7c6",
}
VISIBILITY_LINE = 32  # blank in both files; line 31 is the module's PUBLIC statement
VISIBILITY = {
    "src/atm_phy_bcs/mo_bc_aeropt_splumes.f90":
        "  PUBLIC :: set_time_weight, sp_plume_profile_550, sp_aop_profile_wavelength, nyears\n",
    "src/atm_phy_bcs/mo_bc_aeropt_splumes_opt.f90":
        "  PUBLIC :: set_time_weight, sp_aop_profile, precalc_sp_aop_profile, time_weight, time_weight_bg\n",
}
# mo_bc_aeropt_splumes_memory.f90: TYPE t_bc_spl_field + bc_spl_field (:45-54), size PARAMETERs (:57-61)
MEMORY_SPANS = ((45, 54), (57, 61))


def pinned_lines(root, rel):
    raw = (root / rel).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != PINNED[rel]:
        raise SystemExit(f"{rel}: sha256 {sha} != pinned {PINNED[rel]}")
    print(f"file {rel} sha256 {sha}")
    return raw.decode().splitlines(keepends=True)


def main(root, out):
    root, out = pathlib.Path(root), pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for rel, public in VISIBILITY.items():
        lines = pinned_lines(root, rel)
        i = VISIBILITY_LINE - 1
        if lines[i].strip() or not lines[i - 1].lstrip().startswith("PUBLIC") or lines[i - 1].rstrip().endswith("&"):
            raise SystemExit(f"{rel}: line {VISIBILITY_LINE} is not the blank line after the PUBLIC statement")
        new = lines[:i] + [public] + lines[i + 1:]
        changed = [n + 1 for n, (a, b) in enumerate(zip(lines, new)) if a != b]
        if len(new) != len(lines) or changed != [VISIBILITY_LINE]:
            raise SystemExit(f"{rel}: build copy differs from the pinned file in lines {changed}")
        (out / pathlib.Path(rel).name).write_text("".join(new))
        print(f"  build copy differs from the pinned file in line {VISIBILITY_LINE} only: {public.strip()}")
    rel = "src/atm_phy_bcs/mo_bc_aeropt_splumes_memory.f90"
    lines = pinned_lines(root, rel)
    text = "".join("".join(lines[b - 1:e]) for b, e in MEMORY_SPANS)
    for b, e in MEMORY_SPANS:
        span = "".join(lines[b - 1:e])
        print(f"  span {rel}:{b}-{e} sha256 {hashlib.sha256(span.encode()).hexdigest()}")
    (out / "splumes_memory_decl.inc").write_text(text)


if __name__ == "__main__":
    main(*sys.argv[1:3])
