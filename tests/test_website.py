"""The browser rules in web/ must match the Python features."""
import json
import re
import shutil
import subprocess

import pytest

from miscomm import website
from miscomm.config import REPO_ROOT

WEB = REPO_ROOT / "web"
TEXTS = [
    "", "Fix it", "İyi günler, şunu biraz düzelt ama layout'a dokunma!", "Örneğin \"kırmızı\" gibi renkler olsun, 3 tane yeterli mi?",
    "Read src/app/main.py and https://example.org/a?b=1, then call loadData() without snake_case_name.\n\n```py\nit = this\n```",
    "Make sure that it works, e.g. for 1.5 and 20%. Don't change `config.yaml` or ./lib/x.ts", "bunu şöyle yap; onu silme, sadece ÇĞİ kalsın",
]
RUN = """
const fs = require("fs"), vm = require("vm");
for (const f of ["model.js", "score.js"]) vm.runInThisContext(fs.readFileSync(process.argv[1] + "/" + f, "utf8"));
process.stdout.write(JSON.stringify(JSON.parse(fs.readFileSync(0, "utf8")).map((t) => ({ counts: countText(t), rank: compare("other", "words", countText(t).words) }))));
"""


def study():
    text = (WEB / "model.js").read_text(encoding="utf-8")
    return json.loads(re.search(r"STUDY = (.*);\n$", text, re.S).group(1))


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_browser_features_match_python():
    run = subprocess.run(["node", "-e", RUN, str(WEB)], input=json.dumps(TEXTS), capture_output=True, text=True, check=True)
    for text, got in zip(TEXTS, json.loads(run.stdout)):
        assert got["counts"] == website.text_counts(text), text
        assert sum(got["rank"].values()) == pytest.approx(1) and min(got["rank"].values()) >= -1e-9


def test_exported_rules_are_current_and_page_cannot_send_data():
    assert study()["rules"] == website.rules()
    page = (WEB / "index.html").read_text(encoding="utf-8")
    assert "default-src 'none'" in page and "connect-src" not in page
    assert not re.search(r"fetch\(|XMLHttp|sendBeacon|WebSocket|localStorage|innerHTML", (WEB / "app.js").read_text() + (WEB / "score.js").read_text())


def test_task_rates_and_within_task_auc():
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(1)
    d = pd.DataFrame({"task_type": np.repeat(["a", "b"], 400), "conv_key": np.arange(800) // 2, "x": rng.normal(size=800)})
    d["Y"] = (rng.random(800) < np.where(d.task_type == "a", 0.7, 0.2)).astype(float)
    rates = website.task_rates(d, n_boot=200)
    assert rates["a"]["low"] < 0.7 < rates["a"]["high"] and rates["all"]["n"] == 800
    # a score that only knows the task type says nothing within a task
    only_task = website.within_task_auc(d, (d.task_type == "a").to_numpy(dtype=float), n_boot=50)
    assert only_task["auc"] == 0.5 and website.within_task_auc(d, d.Y.to_numpy(), n_boot=50)["auc"] == 1
