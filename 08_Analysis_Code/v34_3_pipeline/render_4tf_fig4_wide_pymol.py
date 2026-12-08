"""Re-render all 4 Fig. 4d-g TF-DNA complexes horizontally at high resolution (1800x960, tight zoom)
in uniform ChromaMethyl matte style so every 3D structure fills its 71x28 mm showcase cleanly.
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
OUT_DIR = Path(r"e:\antigravity\melody\figures_pub\pdb_renders_fig4_v33")
OUT_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {
    "prot_base": [0xB6 / 255, 0xBF / 255, 0xD2 / 255],
    "prot_alt":  [0x8E / 255, 0xA6 / 255, 0xC4 / 255],
    "dna_a":     [0x4E / 255, 0x75 / 255, 0xBA / 255],
    "dna_b":     [0x5B / 255, 0x9C / 255, 0x88 / 255],
    "hi_coral":  [0xC9 / 255, 0x5A / 255, 0x52 / 255],
    "hi_amber":  [0xDD / 255, 0x98 / 255, 0x39 / 255],
    "zn_ion":    [0x6A / 255, 0x76 / 255, 0x85 / 255],
}

# Rotate 3MLP (EBF1) and 6MG1 (CEBPB) by rz=90 so ALL 4 DNA duplexes lie horizontally!
SPECS = [
    ("5T0U", "ctcf_dna_5t0u",  "tf_dna",    "chain A+B+C",   "chain B+C", (12, -14,  0), 1.2),
    ("1PUE", "spi1_dna_1pue",  "tf_dna",    "chain A+B+E",   "chain A+B", (10, -15,  0), 1.2),
    ("6MG1", "cebpb_5mc_6mg1", "cebpb_5mc", "chain A+B+C+D", "chain C+D", (15, -18, 90), 1.2),
    ("3MLP", "ebf1_dna_3mlp",  "tf_dna",    "chain A+B+C+D", "chain C+D", (20,  15, 90), 1.4),
]


def setup_style() -> None:
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 0)
    cmd.set("antialias", 2)
    cmd.set("orthoscopic", 1)
    cmd.set("ray_trace_mode", 0)
    cmd.set("ray_shadow", 0)
    cmd.set("ambient", 0.50)
    cmd.set("direct", 0.52)
    cmd.set("specular", 0.16)
    cmd.set("shininess", 18)
    cmd.set("depth_cue", 0)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_loop_radius", 0.38)
    cmd.set("cartoon_side_chain_helper", 1)
    cmd.set("cartoon_tube_radius", 0.45)
    cmd.set("cartoon_ring_mode", 3)
    cmd.set("cartoon_ring_finder", 1)
    cmd.set("cartoon_ring_transparency", 0.25)
    cmd.set("cartoon_nucleic_acid_mode", 4)
    cmd.set("stick_radius", 0.22)
    for cname, rgb in COLORS.items():
        cmd.set_color(cname, rgb)


def render_one(pdb_id, stem, mode, keep_sel, dna_orient_sel, rot_xyz, zoom_buf) -> None:
    cif_path = PDB_DIR / f"pdb_0000{pdb_id.lower()}.cif.gz"
    if not cif_path.exists():
        cif_path = PDB_DIR / f"pdb_0000{pdb_id.lower()}.cif"
    assert cif_path.exists(), f"Missing {cif_path}"

    cmd.reinitialize()
    setup_style()
    cmd.load(str(cif_path), "mol")
    cmd.remove(f"not ({keep_sel})")
    cmd.remove("solvent or (inorganic and not resn ZN)")

    cmd.hide("everything", "all")
    cmd.show("cartoon", "polymer.protein or polymer.nucleic")

    if cmd.count_atoms("resn ZN") > 0:
        cmd.show("spheres", "resn ZN")
        cmd.set("sphere_scale", 0.48, "resn ZN")
        cmd.color("zn_ion", "resn ZN")

    for idx, ch in enumerate(cmd.get_chains("polymer.protein")):
        cmd.color("prot_base" if idx % 2 == 0 else "prot_alt", f"polymer.protein and chain {ch}")
    for idx, ch in enumerate(cmd.get_chains("polymer.nucleic")):
        cmd.color("dna_a" if idx % 2 == 0 else "dna_b", f"polymer.nucleic and chain {ch}")

    rx, ry, rz = rot_xyz
    if mode == "cebpb_5mc":
        cmd.select("true_5mc", "resn 5CM+5MC")
        if cmd.count_atoms("true_5mc") > 0:
            cmd.show("sticks", "true_5mc")
            cmd.show("spheres", "true_5mc and name C5A+CM5+C5M")
            cmd.color("hi_coral", "true_5mc")
            cmd.set("sphere_scale", 0.78, "true_5mc and name C5A+CM5+C5M")
        cmd.select("iface", "byres (polymer.protein within 3.6 of polymer.nucleic)")
        cmd.show("sticks", "iface")
        cmd.color("hi_amber", "iface and (sidechain or name CA)")
    else:
        cmd.select("iface", "byres (polymer.protein within 3.5 of polymer.nucleic)")
        cmd.show("sticks", "iface")
        cmd.color("hi_coral", "iface and (sidechain or name CA)")
        cmd.select("dna_contact", "byres (polymer.nucleic within 3.6 of polymer.protein)")
        cmd.show("sticks", "dna_contact and not name P+OP1+OP2+O5'+C5'+C4'+O4'+C3'+O3'+C2'+C1'")
        cmd.color("hi_amber", "dna_contact and not name P+OP1+OP2+O5'+C5'+C4'+O4'+C3'+O3'+C2'+C1'")

    cmd.orient(dna_orient_sel)
    cmd.turn("x", rx)
    cmd.turn("y", ry)
    cmd.turn("z", rz)
    cmd.center("mol")
    cmd.zoom("mol", buffer=zoom_buf, complete=1)

    png_path = OUT_DIR / f"{stem}.png"
    cmd.png(str(png_path), width=1800, height=960, dpi=300, ray=1)
    print(f"RENDERED {pdb_id} -> {png_path.name}", flush=True)


def main() -> None:
    for spec in SPECS:
        render_one(*spec)
    cmd.quit()


if __name__ == "__main__":
    main()
