"""Crop/stitch panels from reports/figures/analysis for the slide deck. No new data."""
from PIL import Image
from pathlib import Path
SRC = Path(__file__).resolve().parent.parent / "reports/figures/analysis"
OUT = Path(__file__).resolve().parent / "img"
OUT.mkdir(exist_ok=True)

def stack(parts, name):
    w = max(p.width for p in parts); h = sum(p.height for p in parts)
    im = Image.new("RGB", (w, h), parts[0].getpixel((5, 5)))
    y = 0
    for p in parts:
        im.paste(p, (0, y)); y += p.height
    im.save(OUT / name)

def hcat(parts, name):
    h = max(p.height for p in parts); w = sum(p.width for p in parts)
    im = Image.new("RGB", (w, h), parts[0].getpixel((5, 5)))
    x = 0
    for p in parts:
        im.paste(p, (x, 0)); x += p.width
    im.save(OUT / name)

# rq1_main: row 1 (normalised L1 depth) + shared x-axis tick labels from the bottom
m = Image.open(SRC / "rq1_main.png")
stack([m.crop((0, 50, 1560, 385)), m.crop((0, 1352, 1560, 1382))], "rq1_main_row1.png")

# rq1_forest: left (T1) and right (T2, with the y labels from the left)
f = Image.open(SRC / "rq1_forest.png")
f.crop((0, 0, 740, 720)).save(OUT / "rq1_forest_T1.png")
strip = Image.new("RGB", (72, 720), f.getpixel((5, 5)))
strip.paste(f.crop((0, 40, 72, 655)), (0, 40))
hcat([strip, f.crop((740, 0, 1440, 720))], "rq1_forest_T2.png")

# rq1_seconds: row 1 (L1 depth, seconds) + bottom x-axis labels
s = Image.open(SRC / "rq1_seconds.png")
stack([s.crop((0, 10, 1560, 335)), s.crop((0, 995, 1560, 1075))], "rq1_seconds_row1.png")

# rq2_scatter: top-left panel (ES trade OFI vs pc1_post)
sc = Image.open(SRC / "rq2_scatter.png")
sc.crop((0, 45, 540, 465)).save(OUT / "rq2_scatter_tl.png")

# rq2_drift: top-left panel (ES event days) + x-axis label strip
d = Image.open(SRC / "rq2_drift.png")
stack([d.crop((0, 45, 600, 374)), d.crop((0, 725, 600, 762))], "rq2_drift_es.png")

# robust_rq1: left column (T1 withdrawal under each setting)
r = Image.open(SRC / "robust_rq1.png")
r.crop((0, 45, 615, 1020)).save(OUT / "robust_T1.png")
