# /// script
# requires-python = ">=3.10, <3.13"
# dependencies = [
#     "pymol-open-source-whl",
# ]
# ///
"""Ray-trace 7 verified experimental RCSB PDB chromatin/TF-DNA biological assemblies
in clean ChromaMethyl visual style:
- Single biological assembly isolated per entry (removing ASU duplicates)
- Soft matte ChromaMethyl shading (ray_trace_mode=0, ray_shadow=0) + connected side-chain sticks
- Horizontal DNA duplex orientation for all TF-DNA complexes (never end-on barrel view)
- Diagonal full-frame view for Nucleosome 1KX5 (zero H3 tail clipping)
- Saves 1200x960 transparent 300 DPI PNG + .pse interactive session file per structure.
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

import pymol  # type: ignore

pymol.pymol_argv = ["pymol", "-cq"]
pymol.finish_launching()

from pymol import cmd  # type: ignore

PDB_DIR = Path(r"e:\antigravity\melody\figures_pub\pdb_structures")
OUT_DIR = Path(r"e:\antigravity\melody\figures_pub\pdb_renders")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Crisp ChromaMethyl editorial molecular colors
COLORS = {
    "prot_base": [0xB6 / 255, 0xBF / 255, 0xD2 / 255],   # Soft cool-lavender ribbon (ChromaMethyl protein)
    "prot_alt":  [0x8E / 255, 0xA6 / 255, 0xC4 / 255],   # Secondary dimer chain steel-slate
    "dna_a":     [0x4E / 255, 0x75 / 255, 0xBA / 255],   # Exact ChromaMethyl hero steel-blue DNA strand 1
    "dna_b":     [0x5B / 255, 0x9C / 255, 0x88 / 255],   # Sage-teal DNA strand 2
    "hi_coral":  [0xC9 / 255, 0x5A / 255, 0x52 / 255],   # Focal crimson-terracotta (5mC / H3K27 / DNA contact)
    "hi_amber":  [0xDD / 255, 0x98 / 255, 0x39 / 255],   # Warm golden ochre (H3K4 / contacted base)
    "hi_purple": [0x88 / 255, 0x6E / 255, 0xAC / 255],   # Dusty lavender (H3 N-terminal tail / coactivator)
    "zn_ion":    [0x6A / 255, 0x76 / 255, 0x85 / 255],   # Structural Zn2+ coordination spheres
}

# Verified single biological assembly chain selections (author chain IDs)
# (pdb_id, stem, mode, keep_sel, dna_orient_sel, rot_xyz, zoom_buf)
SPECS = [
    ("1KX5", "nucleosome_1kx5", "nucleosome", "all", None, (-10, 15, -55), 4.5),
    ("3MLP", "ebf1_dna_3mlp",   "tf_dna",     "chain A+B+C+D", "chain C+D", (20, 15, 0), 3.0),
    ("6MG1", "cebpb_5mc_6mg1",  "cebpb_5mc",  "chain A+B+C+D", "chain C+D", (15, -18, 0), 2.5),
    ("1PUE", "spi1_dna_1pue",   "tf_dna",     "chain A+B+E",   "chain A+B", (10, -15, 0), 2.5),
    ("7VOX", "foxa1_dna_7vox",  "tf_dna",     "chain A+D+E",   "chain D+E", (10, 20, 180), 2.5),
    ("1HCQ", "esr1_dna_1hcq",   "tf_dna",     "chain A+B+C+D", "chain C+D", (12, 10, 0), 2.5),
    ("4IQR", "hnf4a_dna_4iqr",  "tf_dna",     "chain A+B+C+D", "chain C+D", (14, 10, 0), 3.0),
]


def setup_style() -> None:
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 0)
    cmd.set("antialias", 2)
    cmd.set("orthoscopic", 1)
    cmd.set("ray_trace_mode", 0)              # Clean matte ChromaMethyl shading (no heavy black outlines!)
    cmd.set("ray_shadow", 0)
    cmd.set("ambient", 0.50)
    cmd.set("direct", 0.52)
    cmd.set("specular", 0.16)
    cmd.set("shininess", 18)
    cmd.set("depth_cue", 0)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_loop_radius", 0.35)
    cmd.set("cartoon_side_chain_helper", 1)   # Connects side-chain sticks seamlessly to ribbon!
    cmd.set("cartoon_tube_radius", 0.42)
    cmd.set("cartoon_ring_mode", 3)
    cmd.set("cartoon_ring_finder", 1)
    cmd.set("cartoon_ring_transparency", 0.25)
    cmd.set("cartoon_nucleic_acid_mode", 4)
    cmd.set("stick_radius", 0.20)
    for cname, rgb in COLORS.items():
        cmd.set_color(cname, rgb)


def render_one(
    pdb_id: str,
    stem: str,
    mode: str,
    keep_sel: str,
    dna_orient_sel: str | None,
    rot_xyz: tuple[float, float, float],
    zoom_buf: float,
) -> None:
    cif_path = PDB_DIR / f"pdb_0000{pdb_id.lower()}.cif.gz"
    if not cif_path.exists():
        cif_path = PDB_DIR / f"{pdb_id.lower()}.cif"
    assert cif_path.exists(), f"Missing structure file for {pdb_id}: {cif_path}"

    cmd.reinitialize()
    setup_style()
    cmd.load(str(cif_path), "mol")
    if cmd.count_atoms("all") == 0:
        raise RuntimeError(f"0 atoms loaded for {pdb_id}")

    # Isolate verified biological assembly & clean waters/extraneous ions (keep structural ZN!)
    if keep_sel != "all":
        cmd.remove(f"not ({keep_sel})")
    cmd.remove("solvent or (inorganic and not resn ZN)")
    n_atoms = cmd.count_atoms("all")

    cmd.hide("everything", "all")
    cmd.show("cartoon", "polymer.protein or polymer.nucleic")

    # Show structural zinc ions cleanly when present (EBF1, ESR1, HNF4A zinc fingers)
    if cmd.count_atoms("resn ZN") > 0:
        cmd.show("spheres", "resn ZN")
        cmd.set("sphere_scale", 0.45, "resn ZN")
        cmd.color("zn_ion", "resn ZN")

    # Color protein chains in soft ChromaMethyl cool-lavender / steel-slate
    prot_chains = cmd.get_chains("polymer.protein")
    for idx, ch in enumerate(prot_chains):
        if pdb_id == "4IQR" and ch in ("I", "J"):
            cmd.color("hi_purple", f"polymer.protein and chain {ch}")
        else:
            cmd.color("prot_base" if idx % 2 == 0 else "prot_alt", f"polymer.protein and chain {ch}")

    # Color DNA strands in ChromaMethyl steel-blue & sage-teal
    nuc_chains = cmd.get_chains("polymer.nucleic")
    for idx, ch in enumerate(nuc_chains):
        cmd.color("dna_a" if idx % 2 == 0 else "dna_b", f"polymer.nucleic and chain {ch}")

    rx, ry, rz = rot_xyz
    if mode == "nucleosome":
        cmd.select("h3_k27", "polymer.protein and (chain A or chain E) and resi 27")
        cmd.select("h3_k4", "polymer.protein and (chain A or chain E) and resi 4")
        cmd.select("h3_tails", "polymer.protein and (chain A or chain E) and resi 1-38")
        cmd.color("hi_purple", "h3_tails")
        cmd.show("spheres", "h3_k27 or h3_k4")
        cmd.set("sphere_scale", 0.90, "h3_k27 or h3_k4")
        cmd.color("hi_coral", "h3_k27")
        cmd.color("hi_amber", "h3_k4")
        cmd.orient("mol")
        cmd.turn("x", rx)
        cmd.turn("y", ry)
        cmd.turn("z", rz)
        cmd.zoom("mol", buffer=zoom_buf, complete=1)

    elif mode == "cebpb_5mc":
        # Highlight verified 5-methylcytosine (resn 5CM, C5-methyl atom C5A) + contacting sidechains
        cmd.select("true_5mc", "resn 5CM+5MC")
        if cmd.count_atoms("true_5mc") > 0:
            cmd.show("sticks", "true_5mc")
            cmd.show("spheres", "true_5mc and name C5A+CM5+C5M")
            cmd.color("hi_coral", "true_5mc")
            cmd.set("sphere_scale", 0.72, "true_5mc and name C5A+CM5+C5M")
        cmd.select("iface", "byres (polymer.protein within 3.6 of polymer.nucleic)")
        cmd.show("sticks", "iface")
        cmd.color("hi_amber", "iface and (sidechain or name CA)")
        # Orient DNA duplex horizontally across the viewport, then zoom full assembly!
        cmd.orient(dna_orient_sel or "polymer.nucleic")
        cmd.turn("x", rx)
        cmd.turn("y", ry)
        cmd.turn("z", rz)
        cmd.zoom("mol", buffer=zoom_buf, complete=1)

    else:
        cmd.select("iface", "byres (polymer.protein within 3.5 of polymer.nucleic)")
        cmd.show("sticks", "iface")
        cmd.color("hi_coral", "iface and (sidechain or name CA)")
        cmd.select("dna_contact", "byres (polymer.nucleic within 3.6 of polymer.protein)")
        cmd.show("sticks", "dna_contact and not name P+OP1+OP2+O5'+C5'+C4'+O4'+C3'+O3'+C2'+C1'")
        cmd.color("hi_amber", "dna_contact and not name P+OP1+OP2+O5'+C5'+C4'+O4'+C3'+O3'+C2'+C1'")
        # Orient on DNA duplex principal axis (horizontal DNA!) then frame entire complex
        cmd.orient(dna_orient_sel or "polymer.nucleic")
        cmd.turn("x", rx)
        cmd.turn("y", ry)
        cmd.turn("z", rz)
        cmd.zoom("mol", buffer=zoom_buf, complete=1)

    png_path = OUT_DIR / f"{stem}.png"
    pse_path = OUT_DIR / f"{stem}.pse"
    cmd.png(str(png_path), width=1200, height=960, dpi=300, ray=1)
    cmd.save(str(pse_path))
    print(f"RENDERED {pdb_id} -> {png_path.name} ({n_atoms} atoms, prot={prot_chains}, nuc={nuc_chains})")


def main() -> None:
    for spec in SPECS:
        render_one(*spec)
    cmd.quit()


if __name__ == "__main__":
    main()
