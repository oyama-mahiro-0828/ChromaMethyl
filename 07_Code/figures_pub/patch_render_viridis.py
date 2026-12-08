from pathlib import Path
p = Path(r'E:\antigravity\melody\figures_pub\render_thunderbolt_pymol_viridis.py')
s = p.read_text(encoding='utf-8')
old = "    for cname, rgb in COLORS.items():\n        cmd.set_color(cname, rgb)\n"
new = ("    for cname, rgb in COLORS.items():\n        cmd.set_color(cname, rgb)\n"
       "    _viridis = ['#440154','#482878','#3e4989','#31688e','#26828e','#1f9e89',"
       "'#35b779','#6ece58','#b5de2b','#fde725']\n"
       "    for i, hx in enumerate(_viridis):\n"
       "        cmd.set_color(f'viridis_{i}', [int(hx[j:j+2], 16) / 255.0 for j in (1, 3, 5)])\n")
assert old in s
s = s.replace(old, new)
s = s.replace('    cmd.spectrum("b", "viridis", "polymer.protein", minimum=2.0, maximum=12.0)', '    _color_viridis()')
needle = 'def _render(name:'
helper = '''def _color_viridis() -> None:
    edges = np.linspace(2.0, 12.0, 11)
    cmd.color("viridis_0", "polymer.protein")
    for i in range(10):
        lo, hi = edges[i], edges[i + 1]
        cmd.color(f"viridis_{i}", f"polymer.protein and b >= {lo:.3f} and b < {hi:.3f}")


'''
assert needle in s
s = s.replace(needle, helper + needle, 1)
p.write_text(s, encoding='utf-8')
print('patched')
