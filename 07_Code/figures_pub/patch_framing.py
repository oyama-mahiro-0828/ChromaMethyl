from pathlib import Path
p = Path(r'E:\antigravity\melody\figures_pub\render_thunderbolt_pymol_viridis.py')
s = p.read_text(encoding='utf-8')
s = s.replace('_frame("polymer.nucleic", rot=(10, -15, 0), buf=2.8)',
              '_frame("polymer.nucleic", rot=(10, -15, 0), buf=1.9)')
s = s.replace('_frame("polymer.nucleic", rot=(10, -15, 0), buf=2.2)',
              '_frame("polymer.nucleic", rot=(10, -15, 0), buf=1.6)')
s = s.replace('_frame("polymer.nucleic", rot=(8, 12, 0), buf=2.2)',
              '_frame("polymer.nucleic", rot=(8, 12, 0), buf=1.4)')
p.write_text(s, encoding='utf-8')
print('patched framing')
