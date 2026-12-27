Not written here. Each `.jinja` file is a checkpoint's `chat_template` from its
`tokenizer_config.json`, byte for byte, with no header of its own: the tests pin
its sha256, so a header would change the thing they check. litetune 0.4.0
packaged both behind its text-parts block, and these are the parts of those
files after the block.

| file | repository | revision | licence |
|---|---|---|---|
| `qwen3-0.6b-c1899de.chat_template.jinja` | `Qwen/Qwen3-0.6B` | `c1899de289a04d12100db370d81485cdf75e47ca` | Apache-2.0 |
| `qwen2.5-0.5b-instruct-7ae5576.chat_template.jinja` | `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf67be50417f59c2c2f167def9a775` | Apache-2.0 |

From LiteRT-LM, `https://github.com/google-ai-edge/LiteRT-LM` at tag `v0.18.0`
(commit `b2f686e2ed4718fb84ec398a61dd59ca0f0aff27`), Apache-2.0, each file byte
for byte; the git blob is the one `git ls-tree v0.18.0` names for the path, and
the tests check it.

| file | path at v0.18.0 | git blob |
|---|---|---|
| `litert-lm-v0.18.0-qwen2_5.chat_template.jinja` | `models/qwen2_5/chat_template.jinja` | `154f74aaeac0427d24bb789270fd060f90028a0b` |
| `litert-lm-v0.18.0-qwen3-testdata/` | `models/qwen3/testdata/` (three inputs, six goldens) | one per file, in `test_template_checks.py` |

`lfm2.5-350m-9921cd4.chat_template.jinja` is `LiquidAI/LFM2.5-350M`'s
`chat_template.jinja` at `9921cd4d82c0e3986887aa4b376f9446729ef8a3`, byte for
byte, and `lfm2.5-350m-9921cd4.config.json` its `config.json` at the same
revision; `LiquidAI/LFM2.5-1.2B-Instruct` at `b9d816ab510f9a28dca37cb182e9da8b0226e13c`
ships the same bytes. `litert-lm-v0.20.0-lfm2.chat_template.jinja` is
LiteRT-LM's `models/lfm2/chat_template.jinja` at tag `v0.20.0` (commit
`95df4c2a932b4917ace66fcfef6c154e8d2a6699`, git blob
`7025b0189d946d693811095167b15bda54e580ba`); `test_lfm.py` checks both.

Read from the Hub on 2026-12-13, each `chat_template.jinja` or `config.json`
byte for byte at the revision its name abbreviates:

| file | checkpoint | revision |
|---|---|---|
| `lfm2.5-230m-40cb2ad.chat_template.jinja` | `LiquidAI/LFM2.5-230M` | `40cb2ad3b3044d5a41eee083a6103c8b523afa45` |
| `lfm2.5-1.2b-jp-58ef35c.chat_template.jinja` | `LiquidAI/LFM2.5-1.2B-JP` | `58ef35ca21bb2d3ef6e320a938765a9727aefc5d` |
| `lfm2.5-1.2b-jp-202606-52b8b44.chat_template.jinja` | `LiquidAI/LFM2.5-1.2B-JP-202606` | `52b8b4475311a63bf839c6494f78f8ad59d13515` |
| `lfm2.5-2.6b-7141b56.chat_template.jinja`, `lfm2.5-2.6b-7141b56.config.json` | `LiquidAI/LFM2.5-2.6B` | `7141b56cd4650af95c7c7b86983443aed050c96a` |
| `lfm2-700m-86f49fc.chat_template.jinja`, `lfm2-700m-86f49fc.config.json` | `LiquidAI/LFM2-700M` | `86f49fc9a3800c3a325b7320bde179c318062583` |

`lfm2.5-vl-450m-fc6221c.chat_template.jinja` is `LiquidAI/LFM2.5-VL-450M`'s
`chat_template.jinja` at `fc6221ca597f3315e4f82fc2df606783267b34ba`, read from the Hub on
2026-12-23 byte for byte (sha256 `309e586e2eda3d7f2db1e2a045bfb07f4c83798b23f7ac587954426302d508e9`);
`test_lfm_vl.py` checks it.

`smolvlm2-500m-4cde9d2.chat_template.jinja` is the `chat_template` string of
`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`'s `chat_template.json` at
`4cde9d208e19519c36917aa170fffc7e381aa0ad` (Apache-2.0), read 2026-12-23 (sha256
`af80b984f1e7c2dff1bb2dc3ecbf83fe385ab1cf84118b810e4bf64e73b414b8`); the repository has no
`chat_template.jinja`. `test_smolvlm2.py` checks it.

`internvl3-1b-hf-014c058.chat_template.jinja` is `OpenGVLab/InternVL3-1B-hf`'s
`chat_template.jinja` at `014c0583a0d4bedf29fbe2dbff4f865eb998e171`, read 2026-12-23 byte for
byte (sha256 `b3e3fa7cdeceec1d3dfe0d17b77724baf3857714e688f3a700261567e96140eb`). The model
card's metadata says `license: other` and `license_name: qwen`, and its text says "MIT
License" with Qwen2.5 under the Qwen License. `test_internvl3.py` checks it.

`LiquidAI/LFM2.5-1.2B-Thinking` at `fa4681e33c27d2861d1eacc9d29ccb68840344a0` ships
the 350M's template bytes, and `LiquidAI/LFM2-2.6B` at
`36ed799f7024ef169ba92ffe184821835e15cc66` and `LiquidAI/LFM2-2.6B-Exp` at
`2251c865342649ffb4a9f57d07ab2428bb552cf5` ship LFM2-700M's.

`gemma-3-270m-it-ac82b4e.chat_template.jinja` is `google/gemma-3-270m-it`'s
`chat_template.jinja` at `ac82b4e820549b854eebf28ce6dedaf9fdfa17b3` (Gemma Terms of Use),
byte for byte; `test_prompt_mode.py` renders a prompt with it.

`gemma-4-e2b-it-3e22461.chat_template.jinja` is `google/gemma-4-E2B-it`'s
`chat_template.jinja` at `3e22461f65e89153144f8adb70e3b8c2cc9845a7` (Apache-2.0),
byte for byte; `google/gemma-4-E4B-it` at `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`
ships the same bytes. `litert-community-gemma-4-e2b-it-b3ca0d2.chat_template.jinja`
is `litert-community/gemma-4-E2B-it-litert-lm`'s `chat_template.jinja` at
`b3ca0d2f076785a8f4b2219ddbd2bdb99954eae1` (Apache-2.0), the template every Gemma 4
bundle but a tool-path one carries; `test_gemma4_tools.py` checks both.

`gemma-4-31b-it-842da37.chat_template.jinja` is `google/gemma-4-31B-it`'s
`chat_template.jinja` at `842da3794eaa0b77d5f08bae87a17459d91ff475` (Apache-2.0),
byte for byte; `test_gemma4_31b.py` renders the 31B rule's packaged template against it.

`nemotron-3.5-bolt-a72c56a.renderings.json` is not a template: it holds what the chat
template of `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16` at
`a72c56a64fbff24246ca8ffb44e7e445c1d08631` renders, through Jinja2 as transformers 5 does, for
30 conversations made up here: the prompts and turns `tune` renders, and the turns the runtime
renders through a call, a tool's response and after it. Each carries the same conversation in
the shape LiteRT-LM hands a bundle's template. The template itself, which
`-E4B-BF16` at `45cdd367821cb229f1484dfa665954f738f710dc` ships byte for byte, is named by its
sha256 (`models.BOLT_TEMPLATE_SHA256`) and not committed. `test_nemotron_bolt.py` checks the
renderings against the bundle's template.

The goldens are what LiteRT-LM's own `chat_template_test_runner.cc` compares
`PromptTemplate::Apply` -- MiniJinja, after `EditTemplateForMinijinja` -- with,
for `models/qwen3/chat_template.jinja`: `<name>.txt` with `enable_thinking`
false, `<name>-thinking.txt` with it true. The template itself is packaged, as
`src/litetune/templates/litert-lm-v0.18.0-qwen3.jinja`.

`decision-contract-v1.json` holds the golden strings of the decision prompt
contract (`src/litetune/decisions.py`), which litetune's renderer tests against
and flutter_edge_ai's proposed renderer is to test against too. Each case also
carries `decision`, the section-shaped decision its `questions` read as, with
every option spelled out; the test checks it against `decision_from`. Three
cases are rows the option-scoring measurement of 2026-10-15 trained or scored,
rendered here from the dataset's own text and checked equal
to the rows it rendered; the emotion, Noul and Score cases are constructed, and
were never trained.

| case | dataset | revision | licence |
|---|---|---|---|
| `abcd` (state, option ids and descriptions) | `asappresearch/abcd` (GitHub), `data/abcd_v1.1.json.gz` | `6b8700ce67c6b37b062dd7a60abc76d7ef832a97` | MIT |
| `clinc151 in scope`, `clinc151 out of scope` (states and intent ids) | `clinc/clinc_oos` (Hugging Face), config `plus` | `155b9c710419136e17307b80d0a13e68cd46b4ec` | CC BY 3.0 (Larson et al., 2019) |

`qualcomm-npu-logcat/` holds lines of the logcat dumps the hand-made Qualcomm NPU
measurements saved (in the project tree, not this repository:
`measurements/2026-10-31-eg2-npu-aot/device/` and
`measurements/2026-11-04-eg2-image-npu/device/`, a Galaxy S25 Ultra, SM8750), each
line byte for byte and in its order: every `litert` and `tflite` line of the
harness's process, its FastRPC "Created user PD" line, its two FastRPC lines that name
the HTP Skel the DSP read and opened, and up to six
`ActivityManager` lines of another process. `litetune.device_runner`'s Qualcomm
log reader is tested on them.

| file | measured run |
|---|---|
| `text-npu-c4b.logcat.txt` | `2026-10-31-eg2-npu-aot/device/pa3q-35-c4b/npu_lt_c4b.logcat.txt` |
| `text-npu-google.logcat.txt` | `2026-10-31-eg2-npu-aot/device/pa3q-35/npu_google.logcat.txt` |
| `text-cpu.logcat.txt` | `2026-10-31-eg2-npu-aot/device/pa3q-35/cpu_ft4.logcat.txt` |
| `image-npu-ours.logcat.txt` | `2026-11-04-eg2-image-npu/device/ours_npu.logcat.txt` |
| `image-npu-google.logcat.txt` | `2026-11-04-eg2-image-npu/device/google_npu.logcat.txt` |

`hf_processor/<org>--<name>/` holds, for every checkpoint of `hf_configs/` whose config carries
a `vision_config`, the files beside `config.json` that `inputs.takes` reads to tell whether it
takes video: `preprocessor_config.json`, `processor_config.json` and
`video_preprocessor_config.json`, where the checkpoint has them, each byte for byte at the
revision `hf_configs/_revisions.json` names, read from the Hub on 2026-12-27. A file the
checkpoint does not have is not here, and no other file of it is. Its chat template is a fixture
these tests already pin where one holds the same bytes (`tests/llm_video_fixtures.py`,
`TEMPLATES`), checked against the Hub's file on the same day:

- `smolvlm2-500m-4cde9d2.chat_template.jinja` is SmolVLM2's `chat_template.json` string;
- `Qwen/Qwen3.5-2B` at `15852e8c16360a2fea060d615a32b45270f8a8fc` ships the bytes of
  `qwen3.5-0.8b-2fc0636.chat_template.jinja`;
- `google/gemma-4-E2B-it` at `4adf15748de9e1a0097b6274cee9c15836c41c37` and `-E4B-it` at
  `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` ship the bytes of
  `gemma-4-e2b-it-3e22461.chat_template.jinja`;
- `google/embeddinggemma-2`'s, at `914f7f89142e33e77833254d9c9b90c3cef7303b`, which no other
  fixture holds, is `hf_processor/google--embeddinggemma-2/chat_template.jinja` (sha256
  `4b852efc0b9960283e735363331e6f325b33bc74bdbaa076f595bc4e9b94d85e`);
- Nemotron 3.5 Bolt's is not committed (`models.BOLT_TEMPLATE_SHA256`, above), and its files are
  read without it.

`test_inputs_video.py` checks what each checkpoint's files say.

`video/synth-10.5s.mp4` (sha256 `6a568b7654cea465d72e9dd90dc5199aefe58dbfcb0b3c263d6501f2228ae8be`)
is a synthetic clip written for these tests on 2026-12-27 with PyAV: 252 frames at 24 fps,
320x240, H.264 (`libx264`, `yuv420p`); frame `i` has red `(7 i) mod 256`, blue `(3 i) mod 256`
and green rising from 0 to 255 left to right. `test_llm_video_frames_real.py` decodes it.
