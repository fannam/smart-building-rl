"""AdaptiveHBD: identical to WarmupHBD on the kit's plant, finds a changed plant (needs the simulator: SBX_SLOW=1)."""
import json
import os
import re
import shutil

import numpy as np
import pytest

from sbx import paths

pytestmark = pytest.mark.skipif(not os.environ.get("SBX_SLOW"), reason="SBX_SLOW=1 runs the simulator tests")
SCENARIO = "building_train_8/fairbanks_8"


def _run(cls, scenario, steps):
    from sbx.env import Sanitizer, load_env

    params = json.loads((paths.RESULTS / "m54_warmup/params/s1.json").read_text())["params"]
    env, meta, spec = load_env(scenario, paths.KIT)
    obs, _ = env.reset()
    pol, san, actions = cls(meta, spec, params), Sanitizer(spec), []
    for _ in range(steps):
        a = san(pol.get_action(obs))
        actions.append(a["continuous_action"])
        obs, *_ = env.step(a)
    assert pol.stats.get("guarded_steps", 0) == 0 and not getattr(pol, "tracker_dead", False)
    return pol, np.array(actions)


def test_identical_on_the_kit_plant():
    from sbx.analytical.controller.hbd_adaptive import AdaptiveHBD
    from sbx.analytical.controller.hbd_warmup import WarmupHBD

    scen = paths.TRAINING_SCENARIOS / SCENARIO
    pol, a = _run(AdaptiveHBD, scen, 360)
    assert pol.bank_steps >= 36 and pol.water_scale == 1.0 and pol.RECIRCULATION_CAP == 0.7
    assert np.array_equal(a, _run(WarmupHBD, scen, 360)[1])


@pytest.mark.parametrize("line, value, attr, want", [("vav_reheat_water_flowrate", 0.054, "water_scale", 0.5),
                                                      ("max_recirculation", 0.5, "RECIRCULATION_CAP", 0.5)])
def test_finds_a_changed_plant(tmp_path, line, value, attr, want):
    from sbx.analytical.controller.hbd_adaptive import AdaptiveHBD

    scen = tmp_path / SCENARIO
    shutil.copytree(paths.TRAINING_SCENARIOS / SCENARIO, scen)
    gin = scen / "config.gin"
    text, n = re.subn(rf"^{line} = .*$", f"{line} = {value}", gin.read_text(), flags=re.M)
    assert n >= 1
    gin.write_text(text)
    assert getattr(_run(AdaptiveHBD, scen, 360)[0], attr) == pytest.approx(want)
