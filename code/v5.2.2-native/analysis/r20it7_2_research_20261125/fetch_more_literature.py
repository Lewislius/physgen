"""Archive original paper text for the requested 50-paper design comparison.

This downloads documents only. It does not install code, models or datasets.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from html.parser import HTMLParser
from pathlib import Path
import json
import re
import requests

ROOT = Path(__file__).resolve().parent / "additional_papers"
PAPERS = [
    (21, "causal_forcing", "2602.02214"),
    (22, "separable_causal_diffusion", "2602.10095"),
    (23, "diffusion_forcing", "2407.01392"),
    (24, "history_guided", "2502.06764"),
    (25, "self_forcing", "2506.08009"),
    (26, "causvid", "2412.07772"),
    (27, "videoworld", "2501.09781"),
    (28, "videoworld2", "2602.10102"),
    (29, "thinkdiff", "2502.10458"),
    (30, "hunyuanvideo", "2412.03603"),
    (31, "wan", "2503.20314"),
    (32, "videophy2", "2503.06800"),
    (33, "phygenbench", "2410.05363"),
    (34, "physics_iq_verified", "2606.18943"),
    (35, "phyworld", "2411.02385"),
    (36, "invisible_hand", "2606.05328"),
    (37, "physics_two_steps", "2606.06361"),
    (38, "physar", "2504.15932"),
    (39, "video_mirai", "2606.03971"),
    (40, "proar", "2610.03664"),
    (41, "motion_forcing", "2603.10408"),
    (42, "physvid", "2603.26285"),
    (43, "yocausal", "2605.30346"),
    (44, "timestep_quality_decoupling", "2603.25527"),
    (45, "repa", "2410.06940"),
    (46, "rae", "2510.11690"),
    (47, "mmdit_rectified_flow", "2403.03206"),
    (48, "vbench2", "2503.21755"),
    (49, "videoalign", "2501.13918"),
    (50, "videodpo", "2412.14167"),
]

class Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.skip = 0
        self.parts = []
    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.skip += 1
        if not self.skip and tag in {"p", "h1", "h2", "h3", "h4", "tr", "li", "section"}:
            self.parts.append("\n")
    def handle_endtag(self, tag):
        if tag in {"script", "style"} and self.skip:
            self.skip -= 1
        if not self.skip and tag in {"p", "h1", "h2", "h3", "h4", "tr", "li"}:
            self.parts.append("\n")
    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)
    def result(self):
        lines = [re.sub(r"\s+", " ", line).strip() for line in "".join(self.parts).splitlines()]
        return "\n".join(line for line in lines if line)

def fetch(item):
    number, name, arxiv_id = item
    path = ROOT / f"{number:02d}_{name}.source.txt"
    url = f"https://arxiv.org/html/{arxiv_id}"
    result = dict(number=number, name=name, arxiv=arxiv_id, url=url, path=str(path))
    if path.exists() and path.stat().st_size > 10000:
        return dict(result, status="existing", characters=len(path.read_text()))
    try:
        response = requests.get(url, timeout=(12, 45), headers={"User-Agent": "Mozilla/5.0"})
        response.raise_for_status()
        parser = Text()
        parser.feed(response.text)
        content = parser.result()
        if len(content) < 10000 or "Abstract" not in content:
            raise ValueError(f"Not full article text: {len(content)} characters")
        path.write_text(f"Source: {url}\n\n{content}\n")
        return dict(result, status="downloaded", characters=len(content))
    except Exception as error:
        return dict(result, status="unavailable", error=str(error))

if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(fetch, item) for item in PAPERS]):
            result = future.result()
            results.append(result)
            print(json.dumps({key: result[key] for key in ("number", "name", "status", "characters", "error") if key in result}), flush=True)
    (ROOT / "sources.json").write_text(json.dumps(sorted(results, key=lambda x: x["number"]), ensure_ascii=False, indent=2))
