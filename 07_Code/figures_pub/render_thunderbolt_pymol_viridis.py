"""Thunderbolt-style SPI1/CTCF 3D renders with PyMOL.

Outputs (2400 x 1800, 300 dpi, transparent):
  spi1_1pue_macro_surface.png
  spi1_1pue_viridis_zoom.png
  ctcf_5t0u_viridis_zoom.png
  plus .pse sessions.
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

import pymol  # type: ignore

pymol.pymol_argv = ["pymol", "-cq"]
pymol.finish_launching()
from pymol import cmd  # type: ignore
import numpy as np
from scipy.spatial import cKDTree

PDB_DIR = Path(r"e:\antigravity\melody\figures_pub\pdb_structures")
OUT_DIR = Path(r"e:\antigravity\melody\figures_pub\pdb_renders")
OUT_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {
    "prot_base": [0xB6 / 255, 0xBF / 255, 0xD2 / 255],
    "prot_alt": [0x8E / 255, 0xA6 / 255, 0xC4 / 255],
    "dna_a": [0x4E / 255, 0x75 / 255, 0xBA / 255],
    "dna_b": [0x5B / 255, 0x9C / 255, 0x88 / 255],
    "zn_ion": [0x6A / 255, 0x76 / 255, 0x85 / 255],
    "shell": [0.97, 0.98, 1.00],
}


def setup_style() -> None:
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 0)
    cmd.set("antialias", 2)
    cmd.set("orthoscopic", 1)
    cmd.set("ray_trace_mode", 0)
    cmd.set("ray_shadow", 0)
    cmd.set("ambient", 0.52)
    cmd.set("direct", 0.50)
    cmd.set("specular", 0.16)
    cmd.set("shininess", 18)
    cmd.set("depth_cue", 0)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_loop_radius", 0.35)
    cmd.set("cartoon_side_chain_helper", 1)
    cmd.set("cartoon_tube_radius", 0.42)
    cmd.set("cartoon_ring_mode", 3)
    cmd.set("cartoon_ring_finder", 1)
    cmd.set("cartoon_nucleic_acid_mode", 4)
    cmd.set("stick_radius", 0.20)
    for cname, rgb in COLORS.items():
        cmd.set_color(cname, rgb)
    _viridis = ['#440154','#482878','#3e4989','#31688e','#26828e','#1f9e89','#35b779','#6ece58','#b5de2b','#fde725']
    for i, hx in enumerate(_viridis):
        cmd.set_color(f'viridis_{i}', [int(hx[j:j+2], 16) / 255.0 for j in (1, 3, 5)])


def _setup_common(cif: str, keep: str) -> None:
    cmd.reinitialize()
    setup_style()
    cmd.load(str(PDB_DIR / cif), "mol")
    cmd.remove(f"not ({keep})")
    cmd.remove("solvent or (inorganic and not resn ZN)")
    cmd.hide("everything", "all")
    cmd.show("cartoon", "polymer.protein or polymer.nucleic")
    for idx, ch in enumerate(cmd.get_chains("polymer.protein")):
        cmd.color("prot_base" if idx % 2 == 0 else "prot_alt", f"polymer.protein and chain {ch}")
    for idx, ch in enumerate(cmd.get_chains("polymer.nucleic")):
        cmd.color("dna_a" if idx % 2 == 0 else "dna_b", f"polymer.nucleic and chain {ch}")
    if cmd.count_atoms("resn ZN"):
        cmd.show("spheres", "resn ZN")
        cmd.set("sphere_scale", 0.55, "resn ZN")
        cmd.color("zn_ion", "resn ZN")
        cmd.set("sphere_transparency", 0.05, "resn ZN")


def _frame(dna_sel: str, rot=(10, -15, 0), buf=2.5, zoom_sel="mol") -> None:
    cmd.orient(dna_sel)
    cmd.turn("x", rot[0])
    cmd.turn("y", rot[1])
    cmd.turn("z", rot[2])
    cmd.zoom(zoom_sel, buffer=buf, complete=1)


def _residue_distances() -> None:
    """Write nearest protein-residue-to-DNA distance into atom b-factors."""
    dna = cmd.get_coords("polymer.nucleic")
    if dna is None or len(dna) == 0:
        return
    tree = cKDTree(dna)
    model = cmd.get_model("polymer.protein and name CA")
    for atom in model.atom:
        d = float(tree.query(atom.coord)[0])
        sel = f"chain {atom.chain} and resi {atom.resi} and polymer.protein"
        cmd.alter(sel, f"b={d:.4f}")
    cmd.sort()


def _color_viridis() -> None:
    edges = np.linspace(2.0, 12.0, 11)
    cmd.color("viridis_0", "polymer.protein")
    for i in range(10):
        lo, hi = edges[i], edges[i + 1]
        cmd.color(f"viridis_{i}", f"polymer.protein and b >= {lo:.3f} and b < {hi:.3f}")


def _render(name: str, w=2400, h=1800) -> None:
    png = OUT_DIR / name
    pse = OUT_DIR / name.replace(".png", ".pse")
    cmd.png(str(png), width=w, height=h, dpi=300, ray=1)
    cmd.save(str(pse))
    print(f"WROTE {png} ({png.stat().st_size/1e6:.2f} MB)")


def render_spi1_macro() -> None:
    _setup_common("pdb_00001pue.cif.gz", "chain A+B+E")
    cmd.show("surface", "polymer.protein")
    cmd.set("surface_color", "shell", "polymer.protein")
    cmd.set("transparency", 0.78, "polymer.protein")
    cmd.set("surface_quality", 1)
    cmd.show("cartoon", "polymer.protein or polymer.nucleic")
    _frame("polymer.nucleic", rot=(10, -15, 0), buf=1.9)
    _render("spi1_1pue_macro_surface.png")


def render_spi1_viridis() -> None:
    _setup_common("pdb_00001pue.cif.gz", "chain A+B+E")
    _residue_distances()
    _color_viridis()
    cmd.set("transparency", 0.10, "polymer.nucleic")
    iface = "byres (polymer.protein within 4.2 of polymer.nucleic)"
    cmd.select("iface", iface)
    cmd.show("sticks", "iface and not name N+C+O")
    cmd.set("stick_radius", 0.22, "iface")
    cmd.color("dna_a", "polymer.nucleic")
    cmd.set("cartoon_transparency", 0.25, "polymer.nucleic")
    _frame("polymer.nucleic", rot=(10, -15, 0), buf=1.6)
    _render("spi1_1pue_viridis_zoom.png")


def render_ctcf_viridis() -> None:
    _setup_common("pdb_00005t0u.cif", "chain A+B+C")
    _residue_distances()
    _color_viridis()
    iface = "byres (polymer.protein within 4.2 of polymer.nucleic)"
    cmd.select("iface", iface)
    cmd.show("sticks", "iface and not name N+C+O")
    cmd.set("stick_radius", 0.22, "iface")
    cmd.set("cartoon_transparency", 0.25, "polymer.nucleic")
    for idx, ch in enumerate(cmd.get_chains("polymer.nucleic")):
        cmd.color("dna_a" if idx % 2 == 0 else "dna_b", f"polymer.nucleic and chain {ch}")
    _frame("polymer.nucleic", rot=(8, 12, 0), buf=1.4)
    _render("ctcf_5t0u_viridis_zoom.png")


def main() -> None:
    render_spi1_macro()
    render_spi1_viridis()
    render_ctcf_viridis()
    cmd.quit()


if __name__ == "__main__":
    main()
