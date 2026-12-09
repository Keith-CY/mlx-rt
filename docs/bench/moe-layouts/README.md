# Expert layouts of public mixture-of-experts checkpoints

How the experts of public mixture-of-experts checkpoints are stored and packed, and what reading
them with this library takes: the data behind the survey in section 8b of
[docs/design.md](../../design.md).

Read on 2026-12-09 from Hugging Face, without an account: the listing of each repository, its
`config.json`, and the header of each of its safetensors files (the JSON at the start of the
file, by range request). No weights were downloaded. 152 repositories were read, 103 of them
conversions to MLX's format by 25 converters and 49 as the models' authors or other vendors
published them; 146 have expert matrices and are in the table below, each at the revision
given.

## Files

- `repos-mlx.txt`, `repos-published.txt`: the repositories.
- `hf.py`, `survey.py`: the reading. `survey.py` writes one line of JSON per repository;
  `results.jsonl` is those lines. A line has the revision, the parts of `config.json` about
  experts and quantization, every tensor name with its layer and expert numbers replaced by `{n}`
  (with the count, element types and most common shape of the tensors of that name), and, for
  every layer that has a `scales` array, whether its arrays are what `config.json` declares for
  its path, by the rule the library's loaders apply (the element types, the presence of biases,
  the length of a row under the declared group size and bits, and a `global_scale` array where
  one is declared).
- `table.py`: the table below from `results.jsonl`.

```sh
MOE_SURVEY_CACHE=cache python3 survey.py out $(cat repos-mlx.txt repos-published.txt)
cat out/*.json > results.jsonl
python3 table.py results.jsonl repos-published.txt
```

## What the table says

"Reading the experts takes" follows from the layout and from that check; no checkpoint was
loaded. `×n` counts layers. A packing is written mode, bits/group size; `-` is a number the entry
leaves to the mode's default.

- Of the 98 conversions to MLX's format with experts, 84 have one stack per projection
  (`[experts, outputs, inputs]`) packed as `config.json` declares, layer by layer: 60,772 of the
  62,541 packed layers of all the repositories agree with their entry or the default, and the
  rest are in the four repositories named below. One more keeps the gate and up projections as
  one packed stack. Ten store one layer per expert: conversions of Mixtral, OLMoE, Qwen1.5-MoE
  and DBRX made before mlx-lm kept the experts stacked, and one of Kimi K3.1 that keeps the
  experts of each layer in a file of their own (`experts/layer_0001.safetensors`, the tensors
  `e{n}.down_proj.weight`), of which the survey read the first. Three declare their packing
  somewhere else than in the `quantization` entry of `config.json`.
- Of the 48 as published, 23 store one plain layer per expert, 7 a stack with the gate and up
  projections in one array, one plain stacks, and 17 a packed format of their publisher's (fp8
  with block scales, mxfp4 or nvfp4 as bytes with their scales under other names, int4).

## Not in the table

- Without experts: `mlx-community/AI21-Jamba-Reasoning-3B-4bit` and its original,
  `mlx-community/Muse-Glimmer-30B-4bit`, `Jundot/Muse-Glimmer-30B-oQ4e`,
  `lmstudio-community/granite-4.2-30b-MLX-4bit` (in `results.jsonl`).
- `shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-13.5GB` (in `results.jsonl`): a format of its
  own (code books, row indices and `.bin` files beside the safetensors files), not MLX's packing.
- Not read: `inferencerlabs/Muse-Spark-Open-816B-A42B-MLX-Q4i` (the headers of its safetensors
  files are not JSON), and five repositories that answer 401 without an account:
  `meta-llama/Llama-4-Scout-17B-16E-Instruct`, `databricks/dbrx-instruct`,
  `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B`, `meta-models/Muse-Spark-Open-816B-A42B` and
  `meta-models/Muse-Spark-Open-816B-A42B-NVFP4`.

## The repositories

| Architecture | Repository and revision | Kind | Expert matrices | Packing of the experts | Packing of the other layers | Reading the experts takes |
|---|---|---|---|---|---|---|
| ? | meituan-longcat/LongCat-Flash-Lite @ `b62b68827e` | as published | one layer per expert: `mlp.experts.{n}.down_proj.weight` [3072, 1024] BF16 | plain | plain | `SwitchLinear::load_each` |
| afmoe | arcee-ai/Trinity-Mini @ `e7fa016763` | as published | one layer per expert: `mlp.experts.{n}.down_proj.weight` [2048, 1024] BF16 | plain | plain | `SwitchLinear::load_each` |
| afmoe | mlx-community/Trinity-Mini-4bit @ `e8af9e1eaf` | MLX conversion | stacked: `mlp.experts.down_proj.weight` [128, 2048, 128] U32 | affine 4/64 ×90 | affine 8/64 ×282, affine 4/64 ×6 | `SwitchLinear::load` |
| bailing_hybrid | inclusionAI/Ling-3.0-tiny @ `9a98e35fe1` | as published | one layer per expert: `mlp.experts.{n}.down_proj.weight` [1536, 512] BF16 | plain | plain | `SwitchLinear::load_each` |
| bailing_hybrid | hermitdave/Ling-3.2-air-MLX-RCO-4.62bpw @ `0926dd28dd` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [512, 2560, 96] U32 | affine 4/64 ×120, affine 8/64 ×3 | affine 4/64 ×234, affine 8/64 ×161, affine 3/64 ×7, affine 6/64 ×5, affine 2/64 ×1 | `SwitchLinear::load` |
| bailing_hybrid | inferencerlabs/Ling-3.1-flash-1019-MLX-Q6 @ `8e1d38b1fb` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [512, 4096, 240] U32 | undeclared ×204 (no quantization declared) | undeclared ×650 (no quantization declared) | `SwitchLinear::load`, with a `QuantizationConfig` built by hand: `config.json` declares the packing elsewhere |
| bailing_hybrid | rapid-mlx/Ling-3.0-tiny-MLX-4bit @ `9ff45b05f5` | MLX conversion | stacked: `mlp.experts.down_proj.weight` [128, 1536, 64] U32 | affine 4/64 ×69 | affine 4/64 ×236 | `SwitchLinear::load` |
| dbrx | mlx-community/dbrx-instruct-4bit @ `f28fc558fb` | MLX conversion | one layer per expert: `ffn.experts.{n}.v1.weight` [10752, 768] U32 | affine 4/64 ×1920 | affine 4/64 ×121 | `SwitchLinear::load_each` |
| deepseek_v2 | deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct @ `e434a23f91` | as published | one layer per expert: `mlp.experts.{n}.down_proj.weight` [2048, 1408] BF16 | plain | plain | `SwitchLinear::load_each` |
| deepseek_v2 | masahiroid/DeepSeek-Coder-V2-Lite-Instruct-Pyrite-2bit-MLX @ `ac269db58d` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [64, 2048, 88] U32 | affine 2/128 ×52, affine 2/64 ×13, affine 3/64 ×13 | affine 4/64 ×164, affine 2/128 ×27 | `SwitchLinear::load` |
| deepseek_v2 | mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit-AWQ @ `453e1664a8` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [64, 2048, 176] U32 | affine 4/64 ×78 | affine 4/64 ×189, affine 4/32 ×2 | `SwitchLinear::load` |
| deepseek_v2 | mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx @ `5f60ee33ba` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [64, 2048, 176] U32 | affine 4/64 ×78 | affine 4/64 ×191 | `SwitchLinear::load` |
| deepseek_v3 | deepseek-ai/DeepSeek-V3-0324 @ `e9b33add76` | as published | one layer per expert: `mlp.experts.{n}.down_proj.weight` [7168, 2048] F8_E4M3 | plain | plain | the publisher's own packed format: the engine unpacks or repacks it |
| deepseek_v3 | mlx-community/DeepSeek-V3-0324-4bit @ `181c5d53f8` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [256, 7168, 256] U32 | affine 4/64 ×174 | affine 4/64 ×490 | `SwitchLinear::load` |
| deepseek_v32 | deepseek-ai/DeepSeek-V3.2 @ `a7e62ac04e` | as published | one layer per expert: `mlp.experts.{n}.down_proj.weight` [7168, 2048] F8_E4M3 | plain | plain | the publisher's own packed format: the engine unpacks or repacks it |
| deepseek_v32 | baa-ai/DeepSeek-V3.2-RAM-350GB-MLX @ `13a3721608` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [256, 7168, 320] U32 | affine 5/64 ×55, affine 2/64 ×48, affine 4/64 ×40, affine 3/64 ×18, affine 6/64 ×13 | affine 2/64 ×214, affine 8/64 ×160, affine 6/64 ×42, affine 5/64 ×25, affine 3/64 ×17, affine 4/64 ×8 | `SwitchLinear::load` |
| deepseek_v32 | mlx-community/DeepSeek-V3.2-4bit @ `634cea586b` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [256, 7168, 256] U32 | affine 4/64 ×174 | affine 4/64 ×673 | `SwitchLinear::load` |
| deepseek_v4 | deepseek-ai/DeepSeek-V4-Flash-0731 @ `7872f01b1d` | as published | one layer per expert: `ffn.experts.{n}.w1.weight` [2048, 2048] I8 | plain | plain | the publisher's own packed format: the engine unpacks or repacks it |
| deepseek_v4 | Jundot/DeepSeek-V4-Flash-0731-oQ4e-mtp @ `437492512a` | MLX conversion | stacked: `ffn.switch_mlp.down_proj.weight` [256, 4096, 256] U32 | mxfp4 4/32 ×129 | mxfp8 8/32 ×365, affine 8/64 ×147 | `SwitchLinear::load` |
| deepseek_v4 | mlx-community/DeepSeek-V4-Flash-2bit-DQ @ `722bf559b7` | MLX conversion | stacked: `ffn.switch_mlp.down_proj.weight` [256, 4096, 128] U32 | affine 2/64 ×87, affine 2/32 ×42 | affine 4/64 ×512 | `SwitchLinear::load` |
| deepseek_v41 | deepseek-ai/DeepSeek-V4.1-Flash-1017 @ `08c8657f02` | as published | one layer per expert: `ffn.experts.{n}.w1.weight` [2304, 2560] I8 | plain | plain | the publisher's own packed format: the engine unpacks or repacks it |
| deepseek_v41 | ddalcu/DeepSeek-V4.1-Flash-1017-MLX-Serve-iQ-MLX-3.0bpw @ `6da9c4e4b3` | MLX conversion | stacked: `ffn.experts.w1.weight` [384, 2304, 320] U32 | undeclared ×120 (no quantization declared) | undeclared ×288 (no quantization declared) | `SwitchLinear::load`, with a `QuantizationConfig` built by hand: `config.json` declares the packing elsewhere |
| deepseek_v41 | mlx-community/DeepSeek-V4.1-Flash-1017-oQ4e-mtp @ `8080db68c4` | MLX conversion | stacked: `ffn.experts.w1.weight` [384, 2304, 640] U32 | undeclared ×120 (no quantization declared) | undeclared ×288 (no quantization declared) | `SwitchLinear::load`, with a `QuantizationConfig` built by hand: `config.json` declares the packing elsewhere |
| dots1 | rednote-hilab/dots.llm1.inst @ `d18d3ecfbb` | as published | one layer per expert: `mlp.experts.{n}.down_proj.weight` [4096, 1408] BF16 | plain | plain | `SwitchLinear::load_each` |
| dots1 | mlx-community/dots.llm1.inst-mixed-4-6bit @ `a550e0b755` | MLX conversion | stacked: `mlp.experts.down_proj.weight` [128, 4096, 176] U32 | affine 4/64 ×154, affine 6/64 ×29 | affine 4/64 ×375, affine 6/64 ×61 | `SwitchLinear::load` |
| ernie4_5_moe | baidu/ERNIE-4.5-21B-A3B-PT @ `87db954879` | as published | one layer per expert: `mlp.experts.{n}.down_proj.weight` [2560, 1536] BF16 | plain | plain | `SwitchLinear::load_each` |
| ernie4_5_moe | baa-ai/ERNIE-4.5-21B-A3B-PT-RAM-12GB-MLX @ `22a49a8f08` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [64, 2560, 144] U32 | affine 3/64 ×39, affine 4/64 ×29, affine 5/64 ×10, affine 6/64 ×3 | affine 8/64 ×220 | `SwitchLinear::load` |
| ernie4_5_moe | lmstudio-community/ERNIE-4.5-21B-A3B-MLX-4bit @ `add050bc64` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [64, 2560, 192] U32 | affine 4/64 ×81 | affine 4/64 ×224 | `SwitchLinear::load` |
| flint | mlx-community/flint-mixed-3-4bit @ `b1c305855a` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [256, 2048, 48] U32 | affine 3/64 ×141 | affine 4/64 ×344, affine 8/64 ×1 | `SwitchLinear::load` |
| gemma4 | google/gemma-4-26b-a4b-it @ `4d7ae4984b` | as published | stacked: `experts.down_proj` [128, 2816, 704] BF16; stacked, gate and up in one array: `experts.gate_up_proj` [128, 1408, 2816] BF16 | plain | plain | `split`, then `SwitchLinear::new` |
| gemma4 | nvidia/Gemma-4-26B-A4B-NVFP4 @ `a19cfe00be` | as published | one layer per expert: `experts.{n}.down_proj.weight` [2816, 352] U8 | plain | plain | the publisher's own packed format: the engine unpacks or repacks it |
| gemma4 | Jundot/gemma-4-26B-A4B-it-oQ4e-mtp @ `de92aa8114` | MLX conversion | stacked: `experts.switch_glu.down_proj.weight` [128, 2816, 88] U32 | affine 4/64 ×90 | affine 8/64 ×205, affine 5/64 ×1 | `SwitchLinear::load` |
| gemma4 | lmstudio-community/gemma-4-26B-A4B-it-MLX-4bit @ `79290e197d` | MLX conversion | stacked: `experts.switch_glu.down_proj.weight` [128, 2816, 88] U32 | affine 4/64 ×90 | affine 8/64 ×120, affine 4/64 ×116 | `SwitchLinear::load` |
| gemma4 | lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit @ `aa5e2e5037` | MLX conversion | stacked: `experts.switch_glu.down_proj.weight` [128, 2816, 88] U32 | affine 4/64 ×90 | affine 8/64 ×120, affine 4/64 ×116 | `SwitchLinear::load` |
| gemma4 | mlx-community/gemma-4-26b-a4b-it-4bit @ `0d77464eeb` | MLX conversion | stacked: `experts.switch_glu.down_proj.weight` [128, 2816, 88] U32 | affine 4/64 ×90 | affine 4/64 ×206, affine 8/64 ×30 | `SwitchLinear::load` |
| gemma4 | mlx-community/gemma-4-26B-A4B-it-qat-OptiQ-4bit @ `0d71c5e2ed` | MLX conversion | stacked: `experts.switch_glu.down_proj.weight` [128, 2816, 88] U32 | affine 4/64 ×48, affine 8/64 ×42 | affine 8/64 ×234, affine 4/64 ×2 | `SwitchLinear::load` |
| gemma4 | zecanard/gemma-4-26B-A4B-it-uncensored-heretic-ara-MLX-8bit-int8-affine @ `92b379e251` | MLX conversion | stacked: `experts.switch_glu.down_proj.weight` [128, 2816, 176] U32 | affine 8/32 ×90 | affine 8/32 ×206, affine 8/64 ×30 | `SwitchLinear::load` |
| glm4_moe_lite | zai-org/GLM-4.7-Flash @ `7dd20894a6` | as published | one layer per expert: `mlp.experts.{n}.down_proj.weight` [2048, 1536] BF16 | plain | plain | `SwitchLinear::load_each` |
| glm4_moe_lite | lmstudio-community/GLM-4.7-Flash-MLX-8bit @ `0eca07a0c2` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [64, 2048, 384] U32 | affine 8/64 ×138 | affine 8/64 ×425 | `SwitchLinear::load` |
| glm5_next | zai-org/GLM-5.3-Flash @ `46a050bec1` | as published | one layer per expert: `mlp.experts.{n}.down_proj.weight` [4096, 2048] F8_E4M3 | plain | plain | the publisher's own packed format: the engine unpacks or repacks it |
| glm5_next | Jundot/GLM-5.3-Flash-oQ4e-mtp @ `3b7a583188` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [288, 4096, 256] U32 | affine 4/64 ×126 | affine 8/64 ×542 | `SwitchLinear::load` |
| glm_moe_dsa | mlx-community/GLM-5.3-4bit @ `81ad9b73c6` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [256, 6144, 256] U32 | affine 4/64 ×225 | affine 4/64 ×767 | `SwitchLinear::load` |
| gpt_oss | openai/gpt-oss-20b @ `6cee5e81ee` | as published | stacked, gate and up in one array: `mlp.experts.gate_up_proj_blocks` [32, 5760, 90, 16] U8 | plain | plain | the publisher's own packed format: the engine unpacks or repacks it |
| gpt_oss | halley-ai/gpt-oss-20b-MLX-6bit-gs32 @ `a4023c1d7e` | MLX conversion | stacked: `mlp.experts.down_proj.weight` [32, 2880, 540] U32 | affine 6/32 ×72 | affine 6/32 ×122 | `SwitchLinear::load` |
| gpt_oss | lmstudio-community/gpt-oss-120b-MLX-8bit @ `1c03082842` | MLX conversion | stacked: `mlp.experts.down_proj.weight` [128, 2880, 720] U32 | affine 8/64 ×108 | affine 8/64 ×182 | `SwitchLinear::load` |
| gpt_oss | lmstudio-community/gpt-oss-safeguard-20b-MLX-MXFP4 @ `0fd3d24c72` | MLX conversion | stacked: `mlp.experts.down_proj.weight` [32, 2880, 360] U32 | mxfp4 4/32 ×72 | mxfp4 4/32 ×98, affine 8/64 ×24 | `SwitchLinear::load` |
| gpt_oss | mlx-community/gpt-oss-20b-MXFP4-Q8 @ `773a7da77e` | MLX conversion | stacked: `mlp.experts.down_proj.weight` [32, 2880, 360] U32 | mxfp4 4/32 ×72 | affine 8/64 ×122 | `SwitchLinear::load` |
| granitemoe | ibm-granite/granite-3.0-1b-a400m-instruct @ `ffec3c35bd` | as published | stacked: `block_sparse_moe.output_linear.weight` [32, 1024, 512] BF16; stacked, gate and up in one array: `block_sparse_moe.input_linear.weight` [32, 1024, 1024] BF16 | plain | plain | `split`, then `SwitchLinear::new` |
| granitemoehybrid | ibm-granite/granite-4.0-h-tiny @ `791e0d3d28` | as published | stacked: `block_sparse_moe.output_linear.weight` [64, 1536, 512] BF16; stacked, gate and up in one array: `block_sparse_moe.input_linear.weight` [64, 1024, 1536] BF16 | plain | plain | `split`, then `SwitchLinear::new` |
| granitemoehybrid | lmstudio-community/granite-4.0-h-small-MLX-8bit @ `274fe6768a` | MLX conversion | stacked: `block_sparse_moe.switch_mlp.down_proj.weight` [72, 4096, 192] U32 | affine 8/64 ×120 | affine 8/64 ×209 | `SwitchLinear::load` |
| granitemoehybrid | mlx-community/granite-4.0-h-tiny-4bit @ `02c8783da0` | MLX conversion | stacked: `block_sparse_moe.switch_mlp.down_proj.weight` [64, 1536, 64] U32 | affine 4/64 ×120 | affine 4/64 ×169, affine 8/64 ×40 | `SwitchLinear::load` |
| hunyuan | HawkonLi/Hunyuan-A52B-Instruct-2bit @ `49f43b2674` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [16, 6400, 1144] U32 | affine 2/128 ×192 | affine 2/128 ×449 | `SwitchLinear::load` |
| hunyuan_v1_moe | tencent/Hunyuan-A13B-Instruct @ `290ddb9a56` | as published | one layer per expert: `mlp.experts.{n}.down_proj.weight` [4096, 3072] BF16 | plain | plain | `SwitchLinear::load_each` |
| kimi_k2 | moonshotai/Kimi-K2-Instruct @ `fd1984e2b7` | as published | one layer per expert: `mlp.experts.{n}.down_proj.weight` [7168, 2048] F8_E4M3 | plain | plain | the publisher's own packed format: the engine unpacks or repacks it |
| kimi_k2 | mlx-community/Kimi-K2-Instruct-4bit @ `91fb4f9fd1` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [384, 7168, 256] U32 | affine 4/64 ×180 | affine 4/64 ×490 | `SwitchLinear::load` |
| kimi_k25 | moonshotai/Kimi-K2.5 @ `94b44e57fb` | as published | one layer per expert: `mlp.experts.{n}.down_proj.weight_packed` [7168, 256] I32 | plain | plain | the publisher's own packed format: the engine unpacks or repacks it |
| kimi_k25 | mlx-community/Kimi-K2.5 @ `351021afd8` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [384, 7168, 256] U32 | affine 4/32 ×180 | plain | `SwitchLinear::load` |
| kimi_k25 | mlx-community/Kimi-K2.6-mlx-DQ3_K_M-q8 @ `9cb5961bf2` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [384, 7168, 192] U32 | affine 3/- ×164, affine 4/- ×12, affine 5/- ×4 | affine 8/- ×551 | `SwitchLinear::load` |
| kimi_k3 | moonshotai/Kimi-K3 @ `0352df43ab` | as published | one layer per expert: `block_sparse_moe.experts.{n}.w1.weight_packed` [3072, 1792] U8 | plain | plain | the publisher's own packed format: the engine unpacks or repacks it |
| kimi_k3 | mlx-community/Kimi-K3-mlx-reap160-2bit @ `c008fe54e4` | MLX conversion | stacked: `block_sparse_moe.switch_mlp.down_proj.weight` [160, 3584, 192] U32 | affine 2/128 ×276, affine 8/64 ×184 | affine 6/64 ×672, affine 4/64 ×278, affine 8/64 ×143 | `SwitchLinear::load` |
| kimi_k3 | pipenetwork/Kimi-K3-REAP80-MLX-mxfp4-q8 @ `1f5375ed30` | MLX conversion | stacked: `block_sparse_moe.switch_mlp.down_proj.weight` [179, 3584, 384] U32 | mxfp4 4/32 ×276, affine 8/64 ×184 | affine 8/64 ×1093 | `SwitchLinear::load` |
| kimi_k31 | inferencerlabs/Kimi-K3.1-Pro-MLXse @ `b3dbfd447f` | MLX conversion | one layer per expert: `experts/layer_{n}.safetensors:e{n}.down_proj.weight` [3584, 384] U32 | mxfp4 4/32 ×2688 | plain | `SwitchLinear::load_each` |
| kimi_linear | moonshotai/Kimi-Linear-48B-A3B-Instruct @ `e1df551a44` | as published | one layer per expert: `block_sparse_moe.experts.{n}.w1.weight` [1024, 2304] BF16 | plain | plain | `SwitchLinear::load_each` |
| kimi_linear | mlx-community/Kimi-Linear-48B-A3B-Instruct-4bit @ `919175d754` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [256, 2304, 128] U32 | affine 4/64 ×78 | affine 4/64 ×291, affine 8/64 ×26 | `SwitchLinear::load` |
| Klear | mlx-community/Klear-46B-A2.5B-Instruct-3bit @ `6c7e9e3da7` | MLX conversion | stacked: `mlp.experts.down_proj.weight` [256, 2048, 84] U32 | affine 3/64 ×96 | affine 3/64 ×290 | `SwitchLinear::load` |
| laguna | poolside/Laguna-S-2.1 @ `0f57314083` | as published | one layer per expert: `mlp.experts.{n}.down_proj.weight` [3072, 1024] BF16 | plain | plain | `SwitchLinear::load_each` |
| laguna | poolside/Laguna-XS-2.1 @ `c5f36269bb` | as published | one layer per expert: `mlp.experts.{n}.down_proj.weight` [2048, 512] BF16 | plain | plain | `SwitchLinear::load_each` |
| laguna | mlx-community/Laguna-XS-2.1-4bit @ `c42e0a8f8d` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [256, 2048, 64] U32 | affine 4/64 ×117 | affine 4/64 ×322, affine 8/64 ×39 | `SwitchLinear::load` |
| laguna | poolside/Laguna-S-2.1-NVFP4-mlx @ `e6a961c3bb` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [256, 3072, 128] U32 | nvfp4 4/16 ×141 | plain | `SwitchLinear::load` |
| lfm2_moe | LiquidAI/LFM2-24B-A2B @ `20052c41d2` | as published | one layer per expert: `feed_forward.experts.{n}.w1.weight` [1536, 2048] BF16 | plain | plain | `SwitchLinear::load_each` |
| lfm2_moe | LiquidAI/LFM2.5-8B-A1B @ `dd83f5cb02` | as published | one layer per expert: `feed_forward.experts.{n}.w1.weight` [1792, 2048] BF16 | plain | plain | `SwitchLinear::load_each` |
| lfm2_moe | LiquidAI/LFM2.5-8B-A1B-MLX-4bit @ `2e92b640a6` | MLX conversion | stacked: `feed_forward.switch_mlp.down_proj.weight` [32, 2048, 224] U32 | affine 4/64 ×66 | affine 4/64 ×66, affine 6/64 ×1 | `SwitchLinear::load` |
| lfm2_moe | lmstudio-community/LFM2-24B-A2B-MLX-8bit @ `2952d7a123` | MLX conversion | stacked: `feed_forward.switch_mlp.down_proj.weight` [64, 2048, 384] U32 | affine 8/64 ×114 | affine 8/64 ×145 | `SwitchLinear::load` |
| llama4 | mlx-community/Llama-4-Maverick-17B-128E-Instruct-4bit @ `32f16665b6` | MLX conversion | stacked: `feed_forward.experts.down_proj.weight` [128, 5120, 1024] U32 | affine 4/64 ×72 | affine 4/64 ×362 | `SwitchLinear::load` |
| llama4 | mlx-community/Llama-4-Scout-17B-16E-Instruct-4bit @ `f89d3ebf0b` | MLX conversion | stacked: `feed_forward.experts.down_proj.weight` [16, 5120, 1024] U32 | affine 4/64 ×144 | affine 4/64 ×386 | `SwitchLinear::load` |
| longcat_flash_ngram | mlx-community/LongCat-Flash-Lite-4bit @ `0435b3bca4` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [256, 3072, 128] U32 | affine 4/64 ×42 | affine 4/64 ×250, affine 8/64 ×14 | `SwitchLinear::load` |
| mellum | JetBrains/Mellum2.1-12B-A2.5B-Thinking @ `92ddae9fc7` | as published | one layer per expert: `mlp.experts.{n}.down_proj.weight` [2304, 896] BF16 | plain | plain | `SwitchLinear::load_each` |
| mellum | imaadd05/Mellum2.1-12B-A2.5B-Thinking-mlx-nvfp4 @ `509dbbc584` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [64, 2304, 112] U32 | nvfp4 4/16 ×84 | nvfp4 4/16 ×114, affine 8/64 ×28 | `SwitchLinear::load` |
| mellum | mlx-community/Mellum2.1-12B-A2.5B-Thinking-6bit @ `0c4927ce10` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [64, 2304, 168] U32 | affine 6/64 ×84 | affine 6/64 ×114, affine 8/64 ×28 | `SwitchLinear::load` |
| mellum | randmaru/Mellum2.1-12B-A2.5B-Thinking-mlx-mxfp4 @ `20eb30d4d3` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [64, 2304, 112] U32 | mxfp4 4/32 ×84 | mxfp4 4/32 ×114, affine 8/64 ×28 | `SwitchLinear::load` |
| mimo_v2 | XiaomiMiMo/MiMo-V2.6-Flash-RL @ `9ab15d2b55` | as published | one layer per expert: `mlp.experts.{n}.down_proj.weight` [4096, 1024] U8 | plain | plain | the publisher's own packed format: the engine unpacks or repacks it |
| mimo_v2 | mlx-community/MiMo-V2.6-Flash-RL-mxfp4-q8 @ `f12ddf1cca` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [256, 4096, 256] U32 | mxfp4 4/32 ×141 | affine 8/64 ×197 | `SwitchLinear::load` |
| mimo_v2_flash | TensorFold/MiMo-V2.6-Flash-RL-MLX-4bit-MTP @ `16bb7c7ea1` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [256, 4096, 256] U32 | mxfp4 4/32 ×141 | affine 4/64 ×197 | `SwitchLinear::load` |
| minimax_m2 | MiniMaxAI/MiniMax-M2.5 @ `36f171c15d` | as published | one layer per expert: `block_sparse_moe.experts.{n}.w1.weight` [1536, 3072] F8_E4M3 | plain | plain | the publisher's own packed format: the engine unpacks or repacks it |
| minimax_m2 | lmstudio-community/MiniMax-M2.5-MLX-4bit @ `9af822e97a` | MLX conversion | stacked: `block_sparse_moe.switch_mlp.down_proj.weight` [256, 3072, 192] U32 | affine 4/64 ×186 | affine 4/64 ×250, affine 8/64 ×62 | `SwitchLinear::load` |
| minimax_m3_vl | MiniMaxAI/MiniMax-M3 @ `8f11016727` | as published | one layer per expert: `block_sparse_moe.experts.{n}.w1.weight` [3072, 6144] BF16 | plain | plain | `SwitchLinear::load_each` |
| minimax_m3_vl | MiniMaxAI/MiniMax-M3-MXFP8 @ `d2be410f48` | as published | one layer per expert: `block_sparse_moe.experts.{n}.w1.weight` [3072, 6144] F8_E4M3 | plain | plain | the publisher's own packed format: the engine unpacks or repacks it |
| minimax_m3_vl | nvidia/MiniMax-M3-NVFP4 @ `9014640831` | as published | one layer per expert: `block_sparse_moe.experts.{n}.w1.weight` [3072, 3072] U8 | plain | plain | the publisher's own packed format: the engine unpacks or repacks it |
| minimax_m3_vl | mlx-community/MiniMax-M3-4bit @ `29909f4575` | MLX conversion | stacked: `block_sparse_moe.switch_mlp.down_proj.weight` [129, 6144, 384] U32; stacked, gate and up in one array: `block_sparse_moe.switch_mlp.gate_up_proj.weight` [129, 6144, 768] U32 | affine 4/64 ×114 | affine 4/64 ×365, affine 8/64 ×57 | `SwitchLinear::load`, the two projections as one stack whose output the model halves |
| minimax_m3_vl | mlx-community/MiniMax-M3.1-Flash-oQ4e-mtp @ `b377c2da46` | MLX conversion | stacked: `block_sparse_moe.switch_mlp.down_proj.weight` [128, 6144, 384] U32 | nvfp4 4/16 with a scale per expert ×171 | mxfp8 8/32 ×426, affine 5/64 ×78, affine 6/64 ×36, affine 8/64 ×2, affine 4/64 ×2 | `SwitchLinear::load` |
| minimax_m3_vl | mlx-community/MiniMax-M3.1-Flash-Text-4bit @ `a7fbd2db43` | MLX conversion | stacked: `block_sparse_moe.switch_mlp.down_proj.weight` [128, 6144, 384] U32 | nvfp4 4/16 with a scale per expert ×171 | mxfp8 8/32 ×540 | `SwitchLinear::load` |
| mistral3 | mistralai/Mistral-Small-4-119B-2603 @ `7ecb947bde` | as published | stacked: `mlp.experts.down_proj` [128, 4096, 2048] F8_E4M3; stacked, gate and up in one array: `mlp.experts.gate_up_proj` [128, 4096, 4096] F8_E4M3 | plain | plain | the publisher's own packed format: the engine unpacks or repacks it |
| mistral3 | mlx-community/Mistral-Small-4-119B-2603-4bit @ `87b1249207` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [128, 4096, 256] U32 | affine 4/64 ×108 | affine 4/64 ×290, affine 8/64 ×36 | `SwitchLinear::load` |
| mistral3 | mlx-community/Mistral-Small-4-119B-2603-OptiQ-2bit @ `791dc66233` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [128, 4096, 128] U32 | affine 2/64 ×82, affine 4/64 ×26 | affine 4/64 ×326 | `SwitchLinear::load` |
| mixtral | mistralai/Mixtral-8x7B-Instruct-v0.1 @ `602298b38f` | as published | one layer per expert: `block_sparse_moe.experts.{n}.w1.weight` [14336, 4096] BF16 | plain | plain | `SwitchLinear::load_each` |
| mixtral | mlx-community/Mixtral-8x22B-4bit @ `1a80f4b6c8` | MLX conversion | one layer per expert: `block_sparse_moe.experts.{n}.w1.weight` [16384, 768] U32 | affine 4/64 ×1344 | affine 4/64 ×225 | `SwitchLinear::load_each` |
| mixtral | mlx-community/Mixtral-8x7B-Instruct-v0.1 @ `41e3440117` | MLX conversion | one layer per expert: `block_sparse_moe.experts.{n}.w1.weight` [14336, 4096] F16 | plain | plain | `SwitchLinear::load_each` |
| mixtral | mlx-community/Mixtral-8x7B-Instruct-v0.1-4bit @ `4e8f70450c` | MLX conversion | one layer per expert: `block_sparse_moe.experts.{n}.w1.weight` [14336, 512] U32 | affine 4/64 ×768 | affine 4/64 ×162 | `SwitchLinear::load_each` |
| mixtral | mlx-community/Mixtral-8x7B-Instruct-v0.1-hf-4bit-mlx @ `f02ba00fd8` | MLX conversion | one layer per expert: `block_sparse_moe.experts.{n}.w1.weight` [14336, 512] U32 | affine 4/64 ×768 | affine 4/64 ×129 | `SwitchLinear::load_each` |
| mixtral | mlx-community/Nous-Hermes-2-Mixtral-8x7B-DPO-4bit @ `f1d96ffbc6` | MLX conversion | one layer per expert: `block_sparse_moe.experts.{n}.w1.weight` [14336, 512] U32 | affine 4/64 ×768 | affine 4/64 ×128 | `SwitchLinear::load_each` |
| mixtral | mlx-community/NousHermes-Mixtral-8x7B-Reddit-mlx @ `8925da452f` | MLX conversion | one layer per expert: `block_sparse_moe.experts.{n}.w1.weight` [14336, 512] U32 | affine 4/64 ×768 | affine 4/64 ×128 | `SwitchLinear::load_each` |
| muse_spark | amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4 @ `17159bf7d2` | as published | one layer per expert: `mlp.experts.{n}.down_proj.weight` [4096, 2048] BF16/U8 | plain | plain | the publisher's own packed format: the engine unpacks or repacks it |
| muse_spark | mlx-community/Muse-Spark-Open-816B-A42B-4bit @ `a87282dd8b` | MLX conversion | stacked: `mlp.experts.down_proj.weight` [256, 4096, 512] BF16/U32 | affine 4/64 ×180 | plain | `SwitchLinear::load` |
| muse_spark | mlx-community/Muse-Spark-Open-816B-A42B-oQ4e @ `48b8494f68` | MLX conversion | stacked: `mlp.experts.down_proj.weight` [256, 4096, 512] U32 | nvfp4 4/16 with a scale per expert ×180, affine 8/64 ×124, affine 4/64 ×6 | affine 8/64 ×125 | `SwitchLinear::load` |
| muse_spark | staccs/Muse-Spark-Open-816B-A42B-lecore-mlx @ `7a6bb720d9` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [256, 4096, 256] U32 | affine 2/64 ×193, affine 4/64 ×78, affine 3/64 ×39 | affine 3/64 ×123, affine 4/64 ×115, affine 2/64 ×73, affine 6/64 ×1 | `SwitchLinear::load` |
| nemotron_h | lmstudio-community/NVIDIA-Nemotron-3-Nano-30B-A3B-MLX-4bit @ `543873e66e` | MLX conversion | stacked: `mixer.switch_mlp.fc1.weight` [128, 1856, 336] U32 | affine 4/64 ×46 | affine 4/64 ×118 | `SwitchLinear::load` |
| olmoe | allenai/OLMoE-1B-7B-0125-Instruct @ `b89a7c4bc2` | as published | one layer per expert: `mlp.experts.{n}.down_proj.weight` [2048, 1024] BF16 | plain | plain | `SwitchLinear::load_each` |
| olmoe | mlx-community/OLMoE-1B-7B-0125-Instruct-4bit @ `e238441978` | MLX conversion | one layer per expert: `mlp.experts.{n}.down_proj.weight` [2048, 128] U32 | affine 4/64 ×3072 | affine 4/64 ×82 | `SwitchLinear::load_each` |
| phimoe | microsoft/Phi-3.5-MoE-instruct @ `43688451b4` | as published | one layer per expert: `block_sparse_moe.experts.{n}.w1.weight` [6400, 4096] BF16 | plain | plain | `SwitchLinear::load_each` |
| phimoe | mlx-community/Phi-3.5-MoE-instruct-4bit @ `c55613aaad` | MLX conversion | stacked: `block_sparse_moe.switch_mlp.down_proj.weight` [16, 4096, 800] U32 | affine 4/64 ×96 | affine 4/64 ×162 | `SwitchLinear::load` |
| qwen2_moe | Qwen/Qwen1.5-MoE-A2.7B-Chat @ `ec052fda17` | as published | one layer per expert: `mlp.experts.{n}.down_proj.weight` [2048, 1408] BF16 | plain | plain | `SwitchLinear::load_each` |
| qwen2_moe | mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit @ `cf116003d1` | MLX conversion | one layer per expert: `mlp.experts.{n}.down_proj.weight` [2048, 176] U32 | affine 4/64 ×4320 | affine 4/64 ×217 | `SwitchLinear::load_each` |
| qwen3_5_moe | nvidia/Qwen3.6-35B-A3B-NVFP4 @ `1355db6a05` | as published | one layer per expert: `mlp.experts.{n}.down_proj.weight` [2048, 256] U8 | plain | plain | the publisher's own packed format: the engine unpacks or repacks it |
| qwen3_5_moe | Qwen/Qwen3.5-35B-A3B @ `2508b2437e` | as published | stacked: `mlp.experts.down_proj` [256, 2048, 512] BF16; stacked, gate and up in one array: `mlp.experts.gate_up_proj` [256, 1024, 2048] BF16 | plain | plain | `split`, then `SwitchLinear::new` |
| qwen3_5_moe | Qwen/Qwen3.6-35B-A3B @ `345d467b11` | as published | stacked: `mlp.experts.down_proj` [256, 2048, 512] BF16; stacked, gate and up in one array: `mlp.experts.gate_up_proj` [256, 1024, 2048] BF16 | plain | plain | `split`, then `SwitchLinear::new` |
| qwen3_5_moe | lmstudio-community/Qwen3.6-35B-A3B-MLX-4bit @ `0c4a20a643` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [256, 2048, 64] U32 | affine 4/64 ×120 | affine 4/64 ×312, affine 8/64 ×80 | `SwitchLinear::load` |
| qwen3_5_moe | mlx-community/Qwen3.5-35B-A3B-4bit @ `1e20fd8d42` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [256, 2048, 64] U32 | affine 4/64 ×120 | affine 4/64 ×392 | `SwitchLinear::load` |
| qwen3_5_moe | mlx-community/Qwen3.5-35B-A3B-bf16 @ `731d09ba35` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [256, 2048, 512] BF16 | plain | plain | `SwitchLinear::load` |
| qwen3_5_moe | mlx-community/Qwen3.5-397B-A17B-nvfp4 @ `b44096ac77` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [512, 4096, 128] U32 | nvfp4 4/16 ×180 | nvfp4 4/16 ×467, affine 8/64 ×120 | `SwitchLinear::load` |
| qwen3_5_moe | mlx-community/Qwen3.6-35B-A3B-4bit-DWQ @ `73c707af42` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [256, 2048, 64] U32 | affine 4/64 ×120 | affine 8/64 ×272, affine 4/64 ×120 | `SwitchLinear::load` |
| qwen3_5_moe | mlx-community/Qwen3.6-35B-A3B-nvfp4 @ `9c1a3a223d` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [256, 2048, 64] U32 | nvfp4 4/16 ×120 | nvfp4 4/16 ×312, affine 8/64 ×80 | `SwitchLinear::load` |
| qwen3_5_moe | nightmedia/Qwen3.6-35B-A3B-Fable-Holo3.1-Qwopus-KAT-Coder-C-qx86-hi-mlx @ `d45afced67` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [256, 2048, 128] U32 | affine 8/32 ×120 | affine 8/32 ×272, affine 6/64 ×120 | `SwitchLinear::load` |
| qwen3_5_moe | ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit @ `19504d912f` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [256, 2048, 64] U32 | affine 4/64 ×120 | affine 4/64 ×312, affine 8/64 ×80 | `SwitchLinear::load` |
| qwen3_5_moe | TheCluster/Qwen3.5-35B-A3B-Uncensored-HauhauCS-Aggressive-MLX-mxfp4 @ `2ed5fb9032` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [256, 2048, 64] U32 | mxfp4 4/32 ×120 | mxfp4 4/32 ×312, affine 8/64 ×80 | `SwitchLinear::load` |
| qwen3_moe | Qwen/Qwen3-Coder-30B-A3B-Instruct @ `b2cff646eb` | as published | one layer per expert: `mlp.experts.{n}.down_proj.weight` [2048, 768] BF16 | plain | plain | `SwitchLinear::load_each` |
| qwen3_moe | lmstudio-community/Qwen3-Coder-30B-A3B-Instruct-MLX-4bit @ `bbecedefd8` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [128, 2048, 96] U32 | affine 4/64 ×144 | affine 4/64 ×242 | `SwitchLinear::load` |
| qwen3_moe | mlx-community/Qwen3-235B-A22B-4bit @ `72b19a1fe5` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [128, 4096, 192] U32 | affine 4/64 ×282 | affine 4/64 ×472 | `SwitchLinear::load` |
| qwen3_moe | mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit @ `6e302ea604` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [128, 2048, 96] U32 | affine 4/64 ×144 | affine 4/64 ×194, affine 8/64 ×48 | `SwitchLinear::load` |
| qwen3_moe | mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit-dwq-v2 @ `561f984da5` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [128, 2048, 96] U32 | affine 4/64 ×144 | affine 4/64 ×194, affine 8/64 ×48 | `SwitchLinear::load` |
| qwen3_next | Qwen/Qwen3-Coder-Next @ `a7fbcb5c0e` | as published | one layer per expert: `mlp.experts.{n}.down_proj.weight` [2048, 512] BF16 | plain | plain | `SwitchLinear::load_each` |
| qwen3_next | Qwen/Qwen3-Next-80B-A3B-Instruct @ `9c7f2fbe84` | as published | one layer per expert: `mlp.experts.{n}.down_proj.weight` [2048, 512] BF16 | plain | plain | `SwitchLinear::load_each` |
| qwen3_next | lmstudio-community/Qwen3-Coder-Next-MLX-4bit @ `03cba26036` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [512, 2048, 64] U32 | affine 4/64 ×144 | affine 4/64 ×302, affine 8/64 ×96 | `SwitchLinear::load` |
| qwen3_next | NexVeridian/Qwen3-Coder-Next-8bit @ `fbc85334e6` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [512, 2048, 128] U32 | affine 8/64 ×144 | affine 8/64 ×398 | `SwitchLinear::load` |
| qwen3_vl_moe | lmstudio-community/Qwen3-VL-30B-A3B-Instruct-MLX-4bit @ `61c11f42d7` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [128, 2048, 96] U32 | affine 4/64 ×144 | affine 4/64 ×242 | `SwitchLinear::load` |
| qwen4_exp | Qwen/Qwen3.8-Flash-Next @ `812d96e10a` | as published | stacked: `mlp.experts.down_proj` [512, 2560, 640] BF16; stacked, gate and up in one array: `mlp.experts.gate_up_proj` [512, 1280, 2560] BF16 | plain | plain | `split`, then `SwitchLinear::new` |
| qwen4_exp | Sawfwair/Qwen3.8-Flash-Next-MLX-Mixed-2bit @ `a6e3d7a43e` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [512, 2560, 40] U32 | affine 2/128 ×144 | affine 4/64 ×664, affine 4/32 ×128 | `SwitchLinear::load` |
| qwen4_exp | TensorFold/Qwen3.8-Flash-Next-MLX-4bit @ `4fc403bc1b` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [512, 2560, 80] U32 | affine 4/32 ×144 | affine 4/32 ×854 | `SwitchLinear::load` |
| qwen4_moe | Qwen/Qwen4-35B-A3B @ `c93e56b887` | as published | stacked: `mlp.experts.down_proj` [256, 2048, 512] BF16; stacked, gate and up in one array: `mlp.experts.gate_up_proj` [256, 1024, 2048] BF16 | plain | plain | `split`, then `SwitchLinear::new` |
| qwen4_moe | lmstudio-community/Qwen4-35B-A3B-MLX-4bit @ `6a3a6ed7b4` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [256, 2048, 64] U32 | affine 4/64 ×120 | affine 4/64 ×694, affine 8/64 ×80 | `SwitchLinear::load` |
| qwen4_moe | mlx-community/Qwen4-35B-A3B-4bit @ `8f55c0174e` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [256, 2048, 64] U32 | affine 4/64 ×120 | affine 4/64 ×542 | `SwitchLinear::load` |
| qwen4_moe | mlx-community/Qwen4-35B-A3B-oQ4e-mtp @ `b2ba2a33a3` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [256, 2048, 64] U32 | affine 4/64 ×120 | affine 8/64 ×485, affine 4/32 ×128, affine 8/128 ×120, affine 6/64 ×1 | `SwitchLinear::load` |
| solar_open | upstage/Solar-Open-100B @ `1f591439b1` | as published | one layer per expert: `mlp.experts.{n}.down_proj.weight` [4096, 1280] BF16 | plain | plain | `SwitchLinear::load_each` |
| solar_open | mlx-community/Solar-Open-100B-4bit @ `3a1944e955` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [128, 4096, 160] U32 | affine 4/64 ×144 | affine 4/64 ×338 | `SwitchLinear::load` |
| step3p5 | stepfun-ai/Step-3.5-Flash @ `ab446a3de5` | as published | stacked: `moe.down_proj.weight` [288, 4096, 1280] BF16 | plain | plain | `SwitchLinear::load` |
| step3p5 | m-i/Step-3.5-Flash-mixed-2-8bit @ `17746fc1e0` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [288, 4096, 120] U32 | affine 3/64 ×252 | affine 3/64 ×140, affine 4/64 ×94, affine 8/64 ×42, affine 6/64 ×2 | `SwitchLinear::load` |
| step3p5 | mlx-community/Step-3.5-Flash-4bit @ `caad23b041` | MLX conversion | stacked: `mlp.switch_mlp.down_proj.weight` [288, 4096, 160] U32 | affine 4/64 ×252 | affine 4/64 ×236, affine 8/64 ×42 | `SwitchLinear::load` |
