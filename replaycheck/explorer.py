"""Build a self-contained, offline reader for the follow-up."""

import argparse
import json
from pathlib import Path
from . import design as d, redraw, verify


def payload():
    report = json.loads((d.OUT / "summary.json").read_bytes())
    if report["protocol"] != d.digest(d.PAPER) or report["seal"] != d.digest(d.OUT/"commitment.json"):
        raise ValueError("Stale study summary")
    names = [item["name"] for item in json.loads((d.OUT / "tasks.json").read_bytes())["tasks"]]
    models = report["models"]
    ref = json.loads((d.OUT/"references.json").read_bytes())
    ci = json.loads((d.OUT/"reference-intervals.json").read_bytes())
    if not ci["capacity"] == ref["capacity"] == 8:
        raise ValueError("Wrong focal budget")
    for m in d.MODELS:
        models[m]["events"] = []
        models[m]["reference"] = ref["models"][m]
        models[m]["intervals"] = ci["models"][m]
    practice = {m: redraw.events(m, d.OUT) for m in d.MODELS}
    full = json.loads((d.OUT / "redraw.json").read_bytes())
    for m in d.MODELS:
        models[m]["complete"] = full[m]["harm_overlap"]
    # All disagreements on eligible proposals, ordered by the public schedule.
    for k, spec, m, log, counts, info in verify.audited():
        j, order = spec[2], spec[-1]
        for t, (r, alt, status, z) in enumerate(zip(
                log["rows"][0], log["shadows"], info[0], counts[0]["tasks"], strict=True)):
            exposed, choices, immune, _ = status
            if choices[0] == choices[1]:
                continue
            if not (r[0] == d.SHARE and r[7] > r[6] and exposed):
                raise ValueError("Unexpected veto")
            items = practice[m][k, t]
            if len(items) != exposed:
                raise ValueError("Practice audit coverage mismatch")
            wins, losses = map(sum, zip(*items))
            models[m]["events"].append([k+1, t+1, order[t], j, exposed, immune, *r[6:10],
                                        *alt[:2], *z[:6], wins, losses])
    for m, scores in models.items():
        events = scores["events"]
        for key in ("01", "10"):
            ids = [e for e in events if int(e[9]>=e[8]) == int(key[0])]
            check = scores["discord"][key]
            if [len(ids), sum(e[14] for e in ids), sum(e[13]-e[12] for e in ids)] != [
                    check["n"], check["old"], check["new"]]:
                raise ValueError("Event table differs: "+m)
    omission = json.loads((d.OUT/"capacity-sensitivity.json").read_bytes())
    fallback = json.loads((d.OUT/"fallback.json").read_bytes())
    if (omission["capacity"] != 8 or omission["families"] != 37
            or omission["combinations"] != 10295472):
        raise ValueError("Unexpected omission design")
    control = fallback["means"]["sample_keep"]
    if any(control[s] != models["large"]["arms"]["original"][s] for s in ("final", "swap")):
        raise ValueError("Different follow-up control")
    return dict(names=names, models=models, omit=omission["models"], fallback=fallback)


def render(content):
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    if template.count("/*RECORDS*/null") != 1:
        raise ValueError("Expected exactly one data marker")
    encoded = json.dumps(content, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return template.replace("/*RECORDS*/null", encoded.replace("<",r"\u003c")).encode()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    b = render(payload())
    path = Path("docs/check-exposure.html")
    if args.write:
        path.write_bytes(b)
    if path.read_bytes() != b:
        raise ValueError("Regenerate the follow-up reader")
    print("Verified", path, len(b), "bytes")


if __name__ == "__main__":
    main()
