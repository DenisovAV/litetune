"""`llm_video.FRAMES_SCRIPT` in the real `envs.VIDEO_FRAMES`, on a real clip; skipped unless asked.

`test_llm_video_frames.py` runs the parent's side against fakes. This one provisions the
environment (which needs the network the first time), reads SmolVLM2's processor at the spec's
revision from the Hub or its cache, and decodes `fixtures/video/synth-10.5s.mp4` (a 10.5 s,
24 fps clip; tests/fixtures/README.md) with torchcodec and the system FFmpeg:

    LITETUNE_VIDEO_FRAMES_REAL=1 pytest tests/test_llm_video_frames_real.py
"""

from __future__ import annotations

import hashlib
import json
import os

import pytest
from llm_video_fixtures import FIXTURES

from litetune import llm_video

CLIP = FIXTURES / "video" / "synth-10.5s.mp4"
SPEC = llm_video.SMOLVLM2_500M_VIDEO


@pytest.mark.skipif(
    not os.environ.get("LITETUNE_VIDEO_FRAMES_REAL"),
    reason="LITETUNE_VIDEO_FRAMES_REAL is not set; this provisions video-frames and reads the Hub",
)
def test_the_checkpoints_own_sampler_and_video_path_on_a_real_clip(tmp_path):
    sha = hashlib.sha256(CLIP.read_bytes()).hexdigest()
    asked = (("What color is it?", "red"),)
    [facts] = llm_video.TorchcodecVideoDecoder().decode(
        [llm_video.ClipRequest(CLIP, sha, asked)], SPEC, tmp_path / "video"
    )
    assert facts.error is None
    assert facts.proven
    assert facts.proof["pixel_max_abs_diff"] == 0.0
    assert facts.proof["counted_equal"] is True
    # The processor's own expansion of this question is 814 tokens (a run of the real processor
    # outside litetune, 2026-12-27); the completion is " red".
    assert facts.tokens[0][0] == 814
    manifest = llm_video.read_manifest(
        tmp_path / "video" / str(facts.manifest), str(facts.manifest_sha256), SPEC
    )
    assert manifest["indices"] == [0, 27, 55, 83, 111, 139, 167, 195, 223, 251]
    assert manifest["decoded"]["total_frames"] == 252
    assert [(f["width"], f["height"]) for f in manifest["frames"]] == [(320, 240)] * 10
    assert json.loads((tmp_path / "video" / str(facts.manifest)).read_text())["proof"][
        "input_ids_equal"
    ]
