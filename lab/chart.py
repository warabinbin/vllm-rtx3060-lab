"""Render two empirical latency CDFs from measured requests as a static SVG."""
from bisect import bisect_right
from pathlib import Path
import sys

from report import read


def cohort(path):
    data = read(path)
    assert data[-1]["kind"] == "end"
    ticks = [row["t"] for row in data if row["kind"] == "sample"]
    return [row for row in data if row["kind"] == "request" and ticks[0]<=row["t"]<ticks[-1]]


def chart(folder):
    series = [
        ("a", "48 seq / 2048", "#0066ad", ""),
        ("b", "64 seq / 2048", "#ad4900", "9 4"),
        ("c", "64 seq / 1024", "#007765", "3 4"),
    ]
    groups = {k:cohort(folder/f"{k}1.jsonl")+cohort(folder/f"{k}2.jsonl")
              for k, *_ in series}
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 496" role="img">',
           '<title>Share of requests reaching first text and completion by elapsed time</title>',
           '<rect width="1080" height="496" rx="16" fill="#fafbfc"/>',
           '<g font-family="system-ui,sans-serif" fill="#172c40">']
    def label(x,y,s,size=15,anchor="start",weight=400):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>')
    label(30,40,"Qwen3.5-4B  /  96 concurrent clients",24,weight=700)
    label(30,68,"RTX 3060   ·   64 input / 128 output tokens   ·   two 5-minute windows per configuration")
    for i,(k, name, color, dash) in enumerate(series):
        x = 34 + 344*i
        out.append(f'<path d="M{x} 104h40" stroke="{color}" stroke-width="4" stroke-dasharray="{dash or "none"}"/>')
        label(x+50,109,f'{name}  (n={len(groups[k]):,})',16,weight=600)
    for left, field, title, limit in [(78, "first", "First visible text", 12),
                                      (611, "total", "Response complete", 24)]:
        label(left,158,title,19,weight=650)
        for i in range(5):
            y = 420-i*59
            label(left-12,y+5,f"{25*i}%",14,"end")
            out.append(f'<path d="M{left} {y}h422" stroke="#d4dfe6"/>')
        for i in range(7):
            x = left+422*i/6
            label(x,445,str(limit*i//6),14,"middle")
        label(left+211,477,"Seconds since request",15,"middle")
        for k, _, color, dash in series:
            values = sorted(r[field]/1000 for r in groups[k])
            coords = [f"M{left} 420"]
            prev = 0
            for step in range(1, limit*50+1):
                count = bisect_right(values, step/50)
                if count != prev:
                    coords.append(f"H{left+422*step/(limit*50):.2f}V{420-236*count/len(values):.2f}")
                    prev = count
            coords.append(f"H{left+422}")
            out.append(f'<path d="{"".join(coords)}" fill="none" stroke="{color}" stroke-width="3" stroke-dasharray="{dash or "none"}"/>')
    out.append('</g></svg>')
    return "\n".join(out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(chart(Path(sys.argv[1] if len(sys.argv)>1 else "measurements")))
