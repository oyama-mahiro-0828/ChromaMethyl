import re, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
t = open("figures_pub/fig_framework_merged.py", encoding="utf-8").read().split("\n")
print(len(t))
pat = re.compile(r"^def |Fig1_Framework|savefig|save_pub|Local|Global|Skip|Query|t-1|recurr|GNN|graph|node|Pool|panel_label|text\(.*[\"'][abc][\"']|fontweight=.bold")
for i, l in enumerate(t, 1):
    if pat.search(l):
        print(i, l.rstrip()[:150])
