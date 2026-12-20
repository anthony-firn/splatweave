# Models the pipeline asks for

Every model the pipeline loads goes through `splatweave.models.ensure(id)`. This list is for the manifest
(`splatweave/models.json`). Sizes and SHA-256 were read from the Hugging Face API at the revision given (LFS files) or
computed from a local copy of that same revision (small files). All are ungated; the four defaults are Apache-2.0.
The optional TripoSG is restricted: its model card says MIT, but its NOTICE names code under RMBG's non-commercial
licence and the Tencent Hunyuan community licences, so it needs `splatweave models get triposg --allow-restricted`.

| id | what for | needed by |
| --- | --- | --- |
| `wan2.1-vace-14b-q6_k` | the video model (streamed block by block); also the first picture of a project made from text (one frame, VACE blocks not read) | every clip; `new --prompt` |
| `wan2.1-vace-base` | text encoder UMT5-XXL, tokenizer, VAE, scheduler config | the prompt; every clip |
| `lightx2v-wan2.1-t2v-14b-lora` | 4-step shortcut (quality `fast` only) | clips at `fast` |
| `u2net` | cut-out (rembg) | the picture and every view |
| `triposg` (optional) | picture + mask -> closed mesh (guide shape) | not called yet; default needs no model |

`ensure` must return: a file for the first, third and fourth; a folder in the repository's layout for
`wan2.1-vace-base` (the pipeline opens `tokenizer/`, `text_encoder/`, `vae/`, `scheduler/` inside it).

## wan2.1-vace-14b-q6_k

- Source: `QuantStack/Wan2.1_14B_VACE-GGUF`, revision `18432c8dcafd3170bc92ba933510b3bad440f3fe`
- File: `Wan2.1_14B_VACE-Q6_K.gguf`, 14,522,587,040 bytes, sha256 `2d7b6937bfebaad58de5c6c418e9efbaa8686caaf4946718bf416752ccd7e751`
- Licence: Apache-2.0 (repository card; the weights are Wan-AI/Wan2.1-VACE-14B, Apache-2.0:
  https://huggingface.co/Wan-AI/Wan2.1-VACE-14B)

## wan2.1-vace-base

- Source: `Wan-AI/Wan2.1-VACE-1.3B-diffusers`, revision `ec4d2cb062b548996b179d493fdd05340de702a1`
- Licence: Apache-2.0 (repository card; https://github.com/Wan-Video/Wan2.1/blob/main/LICENSE.txt)
- Files (not `transformer/`: the 1.3B transformer is not used):

| path | bytes | sha256 |
| --- | --- | --- |
| `model_index.json` | 408 | `078a0c056f61edae212c2e7e78fcb061e48a9bc886c08fb245bf5e165e371ea2` |
| `scheduler/scheduler_config.json` | 751 | `070dc020808eec985634b83015c1596425c264d8fa80afe22aa1e02e9e903e6c` |
| `tokenizer/special_tokens_map.json` | 7,079 | `456b58fd240a06c743a7c2cf8008bec501240d68ebd1fc4018ea569505fea270` |
| `tokenizer/spiece.model` | 4,548,313 | `e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458` |
| `tokenizer/tokenizer.json` | 16,837,459 | `20a46ac256746594ed7e1e3ef733b83fbc5a6f0922aa7480eda961743de080ef` |
| `tokenizer/tokenizer_config.json` | 61,786 | `89bef11d01c80a229079666dd470d536aba87b8eaa00b51cc481ba625be59269` |
| `text_encoder/config.json` | 850 | `6de5b5703cea483f528659de1e9f3b81955833a027b2a785d3c0f17dc07a938c` |
| `text_encoder/model.safetensors.index.json` | 22,476 | `31c4c7bcce679eaa0dd4667462394ddb013dc2f748e0bffc893dc9146a320dab` |
| `text_encoder/model-00001-of-00003.safetensors` | 4,935,812,536 | `a8e861969c7433e707cc5a74065d795d36cca07ec96eb6763eb4083df7248f58` |
| `text_encoder/model-00002-of-00003.safetensors` | 4,983,103,192 | `d57d948ece4837d850b7a859a4415121d57cacf8b9ee1d4db200c67f592902d7` |
| `text_encoder/model-00003-of-00003.safetensors` | 1,442,935,480 | `0da9ee284e21d1406df708788db1d502d95d75f69faa25cd26151bf8829b7c5f` |
| `vae/config.json` | 724 | `7a3afcf422b9a9d63e0b6ca7e0d3b5193220a61f5b203bb8417900bc090705e8` |
| `vae/diffusion_pytorch_model.safetensors` | 507,591,892 | `d6e524b3fffede1787a74e81b30976dce5400c4439ba64222168e607ed19e793` |

Total about 11.9 GB.

## lightx2v-wan2.1-t2v-14b-lora

- Source: `lightx2v/Wan2.1-T2V-14B-StepDistill-CfgDistill-Lightx2v`, revision `f683105866bf9afe574cb2dea6069c7f3d003e54`
- File: `loras/Wan21_T2V_14B_lightx2v_cfg_step_distill_lora_rank64.safetensors`, 631,344,264 bytes,
  sha256 `1c918df9eaa102766d8f99104209ce55fe7a892278a667a63d721c5d1c18efb1`
- Licence: Apache-2.0 (`LICENSE.txt` in the repository)
- Not yet run by the pipeline: the tests on this machine used the same LoRA as repackaged by Kijai
  (`lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16.safetensors`, no licence file in that repository). Both have
  1,459 keys in the same layout (`diffusion_model.blocks.N....lora_down/lora_up/diff/diff_b`, which `video.open_lora`
  reads); the weights differ (Kijai's is named v2). Pictures from lightx2v's own file still have to be looked at.

## u2net

- Source: rembg's release, `https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx` (not on Hugging
  Face from its authors as far as I found; rembg downloads it from here itself)
- File: `u2net.onnx`, 175,997,641 bytes, sha256 `8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491`
- Licence: Apache-2.0 (U-2-Net, https://github.com/xuebinqin/U-2-Net/blob/master/LICENSE); rembg itself is MIT
- The pipeline sets `U2NET_HOME` to the folder of the returned file, so rembg finds it there and downloads nothing.

A project made from text (`splatweave new P --prompt "..."`) needs no other model: its picture is one 1280x720 frame of
the same video model from the text alone (VACE blocks not read). Measured on the 6 GB card at `fast` (4 steps, LoRA):
1.6 min, 20.5 s a step, 2.35 GB at most on the card; a clean studio picture of the whole object.

The optional image-to-3D model TripoSG (`triposg` in the manifest: VAST-AI/TripoSG @ 2c1c516d22d58db486a058d98d31bb6177344e06,
restricted (see above), 7.95 GB, not a default) is listed there with every file's size and SHA-256; the runner does not call it yet.

## Guide shape model (optional)

The shape step is written against an interface (`shape.py`: picture + mask -> closed mesh, plus the direction the
picture was taken from if known). The default, `inflate`, needs no model (the outline blown up like a cushion);
`--shape none` runs with no guide shape at all (unguided first clips, then the first fit guides). TripoSG is in the
manifest as an optional model; a maker for it needs the TripoSG code installed and is not written yet.
