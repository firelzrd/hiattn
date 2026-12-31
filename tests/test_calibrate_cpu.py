# The arithmetic of overlay/hia/calibrate.py. Needs no GPU, no torch and no vLLM.
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "overlay", "hia"))
import calibrate as c
line = lambda a, b: [a + b * n for n in (65536, 196608)]
at = lambda full, hia, least=4096: c.cross(65536, 196608, line(*full), line(*hia), least)
assert abs(at((0, 1e-4), (8, 2e-5)) - 100000) <= c.STEP            # 1e-4 n = 8 + 2e-5 n
assert abs(at((0, 1e-4), (2, 2e-5)) - 25000) <= c.STEP             # below the first length measured
assert at((0, 1e-4), (2, 2e-5), 53248) == 53248                    # not below what HIA needs
assert at((0, 1e-4), (0, 2e-4)) == 0 and at((0, 1e-5), (50, 0.9e-5)) == 0      # never; only far beyond the longest text
assert at((1, 1e-4), (0, 1e-4)) == 4096                            # always faster
found = dict(tg=dict(min=50176), pp=dict(min=0))
assert c.settings({"VLLM_HIA_TG": "auto,768,4096,8", "VLLM_HIA_PP_MIN": "auto"}, found) == {"VLLM_HIA_TG": "50176,768,4096,8", "VLLM_HIA_PP_MIN": "0"}
assert c.settings({"VLLM_HIA_TG": "61440,768,4096,8", "VLLM_HIA_PP_MIN": "57344"}, found) == {"VLLM_HIA_TG": "61440,768,4096,8", "VLLM_HIA_PP_MIN": "57344"}
print("calibration ok")
