# NVIDIA GeForce RTX 3060

## 2027-01-01, DirectLLM `be18448`, driver 32.0.16.2147

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 3060, 12 GiB, `:`, driver 32.0.16.2147 (2026-11-28) |
| GPU | Vitral display adapter,  GiB, `:`, driver 15.28.12.474 (2026-12-17) |
| CPU | 11th Gen Intel(R) Core(TM) i7-11700F @ 2.50GHz, 8 cores / 16 threads, AVX2 FMA AVX-512F |
| RAM | 63.8 GiB, 3200 MHz |
| Disk | WD_BLACK SN850X 2000GB, NVMe SSD |
| OS | Windows 11 Core 26H2 (build 26300.10251), desktop, power plan custom |
| Software | .NET 10.0.16 (SDK 10.0.405), DirectML 1.15.2+240822-1847.1.1.15.2.2b1544e, DirectLLM `be18448ae415`, Vortice 3.9.0 |
| GPU features | Nvidia, SM 6.8, lanes 32..32 (3584 in all), UMA false, GPU upload heap true, DirectML feature level 6.4, 16 metacommands (A/B: dml-gemm 3.23x) |
| Calibration | VRAM 92.8 GB/s, CPU 38.6 GB/s, upload 12.6 GB/s, GEMM 3.6 TFLOPS, CPU prefill 0.48 TFLOPS, CPU experts 0.67 TFLOPS |

Conditions: Desktop, measured after a reboot with no other applications opened by the contributor. Resident: NVIDIA Overlay, Riot Vanguard tray, NordVPN, Microsoft Defender, the WSL service, and the Claude Code desktop app that drove the run. Other processes held 0.7-0.8 GiB of VRAM. Not disk-bound (about 55 GiB of RAM free). Same driver from first to last run.

### Baseline

#### qwen3-8b-q4_k_m

```
Model: Qwen3 8B Awq Compatible Instruct (qwen3), 36 layers, file 4.68 GiB
Layers: 36/36 on GPU, output head on GPU
Context: 8192 tokens per session, KV 576 MiB in VRAM at the start (4096 tokens), 1152 MiB full (auto: the largest that keeps 75% of the decode estimate at 4096 when full; est. decode 18.0 tok/s at 4096, 19.1 empty and 15.3 (85%) with 8192 full; 12.8 (71%) with 16384 full)
Estimated decode: 17.0 tok/s with the context half full (19.1 empty, 15.3 full; CPU only: 6.5 tok/s) -> GPU
```

**qwen3-8b-q4_k_m**, chat: 486-token prompt, 128 greedy tokens

| Metric | baseline |
|---|---|
| prefill tok/s | 496 ± 13.3 |
| decode tok/s | 24.5 ± 0.2 |

Median ± half the min-max range of 5 runs, alternating after one discarded warm run per arm; other processes held 0.7-0.7 GiB of VRAM.

```
# baseline
src\DirectLLM.Cli\bin\Release\net10.0\dllm.exe run -m qwen3-8b-q4_k_m -p <bench.ps1 chat prompt> -n 128 --temperature 0 --reasoning-effort off --json --speculative off --hot-experts off
```

**qwen3-8b-q4_k_m**, ctx: `docs/design.md` to 1K,4K,8K, 32 greedy tokens per point

| Metric | baseline |
|---|---|
| prefill tok/s to 1K | 509 ± 4.6 |
| decode tok/s at 1K | 24.1 ± 0.0 |
| prefill tok/s to 4K | 448 ± 3.1 |
| decode tok/s at 4K | 22.9 ± 0.1 |
| prefill tok/s to 8K | 362 ± 0.6 |
| decode tok/s at 8K | 22.4 ± 0.0 |

Median ± half the min-max range of 5 runs, alternating after one discarded warm run per arm; other processes held 0.7-0.7 GiB of VRAM.

```
# baseline
src\DirectLLM.Cli\bin\Release\net10.0\dllm.exe dev ctxbench -m qwen3-8b-q4_k_m --text docs/design.md --points 1K,4K,8K --decode 32 --json --speculative off
```

Null run:

**qwen3-8b-q4_k_m**, chat: 486-token prompt, 128 greedy tokens

| Metric | baseline | baseline (again) | Change | Verdict |
|---|---|---|---|---|
| prefill tok/s | 492 ± 4.4 | 493 ± 6.0 | +0.3% | noise |
| decode tok/s | 24.0 ± 0.1 | 23.9 ± 0.1 | +-0.0% | noise |

Median ± half the min-max range of 5 runs, alternating after one discarded warm run per arm; other processes held 0.7-0.7 GiB of VRAM. Greedy outputs identical across arms: yes.

#### qwen3-30b-a3b-q4_k_m

```
Model: Qwen3 30B Gptq Fp16 (qwen3moe), 48 layers, 128 experts top-8, file 17.28 GiB
Layers: 48/48 on GPU, output head on GPU
Context: 8192 tokens per session, KV 384 MiB in VRAM at the start (4096 tokens), 768 MiB full (auto: the largest that keeps 75% of the decode estimate at 4096 when full; est. decode 31.8 tok/s at 4096, 34.1 empty and 26.2 (82%) with 8192 full; 21.1 (66%) with 16384 full)
Estimated decode: 29.3 tok/s with the context half full (33.6 empty, 25.8 full; CPU only: 16.0 tok/s) -> GPU
```

**qwen3-30b-a3b-q4_k_m**, chat: 486-token prompt, 128 greedy tokens

| Metric | baseline |
|---|---|
| prefill tok/s | 269 ± 0.9 |
| decode tok/s | 43.1 ± 0.2 |

Median ± half the min-max range of 5 runs, alternating after one discarded warm run per arm; other processes held 0.7-0.7 GiB of VRAM.

```
# baseline
src\DirectLLM.Cli\bin\Release\net10.0\dllm.exe run -m qwen3-30b-a3b-q4_k_m -p <bench.ps1 chat prompt> -n 128 --temperature 0 --reasoning-effort off --json --speculative off --hot-experts off
```

**qwen3-30b-a3b-q4_k_m**, ctx: `docs/design.md` to 1K,4K,8K, 32 greedy tokens per point

| Metric | baseline |
|---|---|
| prefill tok/s to 1K | 455 ± 14.1 |
| decode tok/s at 1K | 33.2 ± 0.5 |
| prefill tok/s to 4K | 681 ± 1.8 |
| decode tok/s at 4K | 39.3 ± 0.3 |
| prefill tok/s to 8K | 442 ± 0.5 |
| decode tok/s at 8K | 36.0 ± 0.2 |

Median ± half the min-max range of 5 runs, alternating after one discarded warm run per arm; other processes held 0.7-0.7 GiB of VRAM.

```
# baseline
src\DirectLLM.Cli\bin\Release\net10.0\dllm.exe dev ctxbench -m qwen3-30b-a3b-q4_k_m --text docs/design.md --points 1K,4K,8K --decode 32 --json --speculative off
```

Null run:

**qwen3-30b-a3b-q4_k_m**, chat: 486-token prompt, 128 greedy tokens

| Metric | baseline | baseline (again) | Change | Verdict |
|---|---|---|---|---|
| prefill tok/s | 269 ± 1.3 | 269 ± 1.3 | -0.2% | noise |
| decode tok/s | 43.0 ± 0.1 | 43.2 ± 0.1 | +0.4% | noise |

Median ± half the min-max range of 5 runs, alternating after one discarded warm run per arm; other processes held 0.7-0.7 GiB of VRAM. Greedy outputs identical across arms: yes.

Noise floor (null run): 8B prefill +0.3%, decode 0.0%; 30B prefill -0.2%, decode +0.4%.

### Kernel paths

```
Kernel paths:
  wave-reduction   wave32     measured, the prior, kept over tree at 1.03x
  gemm-q4k         int8       measured, the prior, kept over fp32 at 0.50x
  gemm-q6k         int8       measured, the prior, kept over fp32 at 0.52x
  gemm-q8          int8       measured, the prior, kept over fp32 at 0.47x
  expert-tiles     mixed-small measured, 1.12x over mixed
  weight-buffers   staging    only candidate
  gdn-lanes        lanes8     measured, the prior, kept over lanes2 at 1.01x, lanes4 at 0.88x
  attn-tile-shape  fp32-half-tq measured, 1.83x over dot2
  attn-wave        shared     only candidate
  attn-prefill     own        measured, the prior, kept over dml at 0.77x
  dml-gemm         dml        measured, 3.50x over own
  dml-gemm-q4      own        measured, the prior, kept over dml-nometa at 0.58x
  matvec-shape     rows4      measured, the prior, kept over rows2 at 0.53x, lanes32 at 0.93x
  matvec-wave      driver     only candidate
  int8-gemm-tiles  split16    measured, the prior, kept over split16-long at 0.80x, split8 at 1.01x
  fp32-gemm-tiles  groupshared only candidate
  decode-readback  copies     measured, the prior, kept over direct at 1.05x
```

```
wave-reduction:wave64  Gated: NVIDIA GeForce RTX 3060 cannot pin 64-lane waves (shader model 6.8, lanes 32..32; [WaveSize] needs 6.6 and a lane range that contains it)
weight-buffers:direct  Gated: direct weight buffers need a UMA adapter (an integrated GPU); this one has its own video memory
attn-wave:wave8  Gated: NVIDIA GeForce RTX 3060 cannot pin 8-lane waves (shader model 6.8, lanes 32..32; [WaveSize] needs 6.6 and a lane range that contains it)
attn-wave:wave16  Gated: NVIDIA GeForce RTX 3060 cannot pin 16-lane waves (shader model 6.8, lanes 32..32; [WaveSize] needs 6.6 and a lane range that contains it)
attn-wave:wave32  Gated: every wave has 32 lanes on this device
attn-wave:wave64  Gated: NVIDIA GeForce RTX 3060 cannot pin 64-lane waves (shader model 6.8, lanes 32..32; [WaveSize] needs 6.6 and a lane range that contains it)
dml-gemm-q4:dml  Blacklisted: the device was removed during its check: the device was removed earlier (887A0006); recreate it
matvec-shape:lanes16-rows2  Gated: no reason to expect a gain on Nvidia
matvec-shape:sliced  Gated: no reason to expect a gain on Nvidia
matvec-wave:wave8  Gated: NVIDIA GeForce RTX 3060 cannot pin 8-lane waves (shader model 6.8, lanes 32..32; [WaveSize] needs 6.6 and a lane range that contains it)
matvec-wave:wave16  Gated: NVIDIA GeForce RTX 3060 cannot pin 16-lane waves (shader model 6.8, lanes 32..32; [WaveSize] needs 6.6 and a lane range that contains it)
matvec-wave:wave32  Gated: every wave has 32 lanes on this device
matvec-wave:wave64  Gated: NVIDIA GeForce RTX 3060 cannot pin 64-lane waves (shader model 6.8, lanes 32..32; [WaveSize] needs 6.6 and a lane range that contains it)
fp32-gemm-tiles:wave16  Gated: needs waves of exactly 16 lanes; the device runs 32..32
```

`dllm dev kernels`: 11 candidates FAIL after a device removal (see Notes).

<details><summary>dllm dev kernels</summary>

```
NVIDIA GeForce RTX 3060: Nvidia, SM 6.8, lanes 32..32, 3584 lanes in all (28 units), GPU upload heap, 16-bit ops, heap tier 2, DirectML 1.15.2.0 (feature level 6.4)
  wave-reduction   tree       pass    error 4.9E-007
  wave-reduction   wave32     pass    error 4.9E-007
  wave-reduction   wave64     gated   NVIDIA GeForce RTX 3060 cannot pin 64-lane waves (shader model 6.8, lanes 32..32; [WaveSize] needs 6.6 and a lane range that contains it)
  gemm-q4k         int8       pass    error 1.1E-007
  gemm-q4k         fp32       pass    error 3.0E-007
  gemm-q6k         int8       pass    error 1.0E-007
  gemm-q6k         fp32       pass    error 2.9E-007
  gemm-q8          int8       pass    error 7.3E-008
  gemm-q8          fp32       pass    error 2.9E-007
  expert-tiles     mixed      pass    error 1.2E-007
  expert-tiles     mixed-small pass    error 1.2E-007
  expert-tiles     uniform    pass    error 1.2E-007
  weight-buffers   staging    pass    error 1.1E-007
  weight-buffers   direct     gated   direct weight buffers need a UMA adapter (an integrated GPU); this one has its own video memory
  gdn-lanes        lanes2     pass    error 1.2E-007
  gdn-lanes        lanes4     pass    error 1.1E-007
  gdn-lanes        lanes8     pass    error 1.1E-007
  attn-tile-shape  fp32       pass    error 1.9E-007
  attn-tile-shape  fp32-half-tq pass    error 1.9E-007
  attn-tile-shape  dot2       pass    error 7.2E-005
  attn-tile-shape  dot2-half-tq pass    error 7.2E-005
  attn-tile-shape  dot2-double-tk pass    error 7.2E-005
  attn-wave        shared     pass    error 6.7E-005
  attn-wave        wave8      gated   NVIDIA GeForce RTX 3060 cannot pin 8-lane waves (shader model 6.8, lanes 32..32; [WaveSize] needs 6.6 and a lane range that contains it)
  attn-wave        wave16     gated   NVIDIA GeForce RTX 3060 cannot pin 16-lane waves (shader model 6.8, lanes 32..32; [WaveSize] needs 6.6 and a lane range that contains it)
  attn-wave        wave32     gated   every wave has 32 lanes on this device
  attn-wave        wave64     gated   NVIDIA GeForce RTX 3060 cannot pin 64-lane waves (shader model 6.8, lanes 32..32; [WaveSize] needs 6.6 and a lane range that contains it)
  attn-prefill     own        pass    error 6.7E-005
  attn-prefill     dml        pass    error 5.8E-004
  dml-gemm         own        pass    error 3.1E-007
  dml-gemm         dml        pass    error 1.9E-003
  dml-gemm         dml-nometa pass    error 5.0E-004
  dml-gemm-q4      own        pass    error 8.1E-008
  dml-gemm-q4      dml        FAIL    threw: the device was removed earlier (887A0006); recreate it
  dml-gemm-q4      dml-nometa FAIL    threw: the device was removed earlier (887A0006); recreate it
  matvec-shape     rows4      FAIL    threw: the device was removed earlier (887A0006); recreate it
  matvec-shape     rows2      FAIL    threw: the device was removed earlier (887A0006); recreate it
  matvec-shape     lanes32    FAIL    threw: the device was removed earlier (887A0006); recreate it
  matvec-shape     lanes16-rows2 gated   no reason to expect a gain on Nvidia
  matvec-shape     sliced     gated   no reason to expect a gain on Nvidia
  matvec-wave      driver     FAIL    threw: the device was removed earlier (887A0006); recreate it
  matvec-wave      wave8      gated   NVIDIA GeForce RTX 3060 cannot pin 8-lane waves (shader model 6.8, lanes 32..32; [WaveSize] needs 6.6 and a lane range that contains it)
  matvec-wave      wave16     gated   NVIDIA GeForce RTX 3060 cannot pin 16-lane waves (shader model 6.8, lanes 32..32; [WaveSize] needs 6.6 and a lane range that contains it)
  matvec-wave      wave32     gated   every wave has 32 lanes on this device
  matvec-wave      wave64     gated   NVIDIA GeForce RTX 3060 cannot pin 64-lane waves (shader model 6.8, lanes 32..32; [WaveSize] needs 6.6 and a lane range that contains it)
  int8-gemm-tiles  split16    FAIL    threw: the device was removed earlier (887A0006); recreate it
  int8-gemm-tiles  split16-long FAIL    threw: the device was removed earlier (887A0006); recreate it
  int8-gemm-tiles  split8     FAIL    threw: the device was removed earlier (887A0006); recreate it
  fp32-gemm-tiles  groupshared FAIL    threw: the device was removed earlier (887A0006); recreate it
  fp32-gemm-tiles  wave16     gated   needs waves of exactly 16 lanes; the device runs 32..32
  decode-readback  copies     pass    error 0.0E+000
  decode-readback  direct     FAIL    threw: the device was removed earlier (887A0006); recreate it
11 candidate(s) failed.
```

</details>

<details><summary>Cached kernel calibration (gpu-*.json); calibrate.json could not be produced</summary>

```json
{
  "Schema": "gpu calibration v1",
  "Key": "NVIDIA GeForce RTX 3060 [10de:2504:153610de:a1] driver 32.0.16.2147, DirectML 1.15.2.0",
  "Caps": {
    "AdapterName": "NVIDIA GeForce RTX 3060",
    "VendorId": 4318,
    "DeviceId": 9476,
    "DriverVersion": "32.0.16.2147",
    "Software": false,
    "ShaderModel": 104,
    "WaveOps": true,
    "WaveLaneCountMin": 32,
    "WaveLaneCountMax": 32,
    "TotalLaneCount": 3584,
    "Native16BitShaderOps": true,
    "Int64ShaderOps": true,
    "Uma": false,
    "CacheCoherentUma": false,
    "ResourceHeapTier": 2,
    "TiledResourcesTier": 4,
    "GpuUploadHeap": true,
    "CopyQueueTimestamps": true,
    "WaveMmaTier": 0,
    "DirectMLVersion": "1.15.2.0",
    "DirectMLFeatureLevel": "6.4",
    "MetaCommands": "Conv (Convolution), CopyTensor, MVN (Mean Variance Normalization), GEMM (General matrix multiply), Conv (Convolution), GEMM (General matrix multiply), MVN (Mean Variance Normalization), Pooling, Direct Storage, GEMM (General matrix multiply), MHA (Multi-Head Attention), MHA (Multi-Head Attention), MVN (Mean Variance Normalization), QuantizedGEMM (Quantized General matrix multiply), DSR_SUPERRES_METACOMMAND, GUID_APPLICATION_SPECIFIC_DRIVER_STATE_BLOB",
    "MetaCommandCount": 16,
    "DerivedComputeUnits": 28,
    "Class": 4
  },
  "Unusable": null,
  "UnusableSelector": null,
  "UnusableStamp": null,
  "Trying": null,
  "UpdatedUtc": "2027-01-01T12:50:33.7879826Z",
  "Selectors": {
    "wave-reduction": {
      "Stamp": "eb85301281735686",
      "State": "Measured",
      "Chosen": "wave32",
      "Prior": "wave32",
      "Inputs": null,
      "MeasuredUtc": "2027-01-01T12:49:28.5328579Z",
      "Candidates": [
        {
          "Name": "tree",
          "Status": "Measured",
          "Reason": null,
          "Seconds": 0.002459616,
          "Ratio": 1.0253177731808543,
          "Error": 4.86141195077851E-07,
          "MeasuredUtc": "2027-01-01T12:49:28.3849303Z",
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "wave32",
          "Status": "Chosen",
          "Reason": null,
          "Seconds": 0.002521888,
          "Ratio": 1,
          "Error": 4.86141195077851E-07,
          "MeasuredUtc": "2027-01-01T12:49:28.4335632Z",
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "wave64",
          "Status": "Gated",
          "Reason": "NVIDIA GeForce RTX 3060 cannot pin 64-lane waves (shader model 6.8, lanes 32..32; [WaveSize] needs 6.6 and a lane range that contains it)",
          "Seconds": null,
          "Ratio": null,
          "Error": null,
          "MeasuredUtc": null,
          "Crashes": 0,
          "Failures": 0
        }
      ]
    },
    "gemm-q4k": {
      "Stamp": "705acd37bb78b05a",
      "State": "Measured",
      "Chosen": "int8",
      "Prior": "int8",
      "Inputs": null,
      "MeasuredUtc": "2027-01-01T12:49:29.0454909Z",
      "Candidates": [
        {
          "Name": "int8",
          "Status": "Chosen",
          "Reason": null,
          "Seconds": 0.011895775999999999,
          "Ratio": 1,
          "Error": 1.0852158524542217E-07,
          "MeasuredUtc": "2027-01-01T12:49:28.6886766Z",
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "fp32",
          "Status": "Measured",
          "Reason": null,
          "Seconds": 0.023593087999999998,
          "Ratio": 0.5042059776151387,
          "Error": 3.021154959240113E-07,
          "MeasuredUtc": "2027-01-01T12:49:28.8193833Z",
          "Crashes": 0,
          "Failures": 0
        }
      ]
    },
    "gemm-q6k": {
      "Stamp": "b46ea3d54802211e",
      "State": "Measured",
      "Chosen": "int8",
      "Prior": "int8",
      "Inputs": null,
      "MeasuredUtc": "2027-01-01T12:49:29.5550144Z",
      "Candidates": [
        {
          "Name": "int8",
          "Status": "Chosen",
          "Reason": null,
          "Seconds": 0.012157504,
          "Ratio": 1,
          "Error": 1.0465770034257273E-07,
          "MeasuredUtc": "2027-01-01T12:49:29.201319Z",
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "fp32",
          "Status": "Measured",
          "Reason": null,
          "Seconds": 0.023234783999999998,
          "Ratio": 0.523245836931387,
          "Error": 2.87845485326577E-07,
          "MeasuredUtc": "2027-01-01T12:49:29.3302754Z",
          "Crashes": 0,
          "Failures": 0
        }
      ]
    },
    "gemm-q8": {
      "Stamp": "6af536e1dceeeb4a",
      "State": "Measured",
      "Chosen": "int8",
      "Prior": "int8",
      "Inputs": null,
      "MeasuredUtc": "2027-01-01T12:49:30.0611604Z",
      "Candidates": [
        {
          "Name": "int8",
          "Status": "Chosen",
          "Reason": null,
          "Seconds": 0.011377696,
          "Ratio": 1,
          "Error": 7.29214438777936E-08,
          "MeasuredUtc": "2027-01-01T12:49:29.7052695Z",
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "fp32",
          "Status": "Measured",
          "Reason": null,
          "Seconds": 0.024157696,
          "Ratio": 0.47097604009918825,
          "Error": 2.8645200482316996E-07,
          "MeasuredUtc": "2027-01-01T12:49:29.8377121Z",
          "Crashes": 0,
          "Failures": 0
        }
      ]
    },
    "expert-tiles": {
      "Stamp": "2bc81af0fd18458b",
      "State": "Measured",
      "Chosen": "mixed-small",
      "Prior": "mixed",
      "Inputs": "gemm-q4k:int8",
      "MeasuredUtc": "2027-01-01T12:49:30.4914415Z",
      "Candidates": [
        {
          "Name": "mixed",
          "Status": "Measured",
          "Reason": null,
          "Seconds": 0.003617384,
          "Ratio": 1,
          "Error": 1.2068841548771323E-07,
          "MeasuredUtc": "2027-01-01T12:49:30.1723233Z",
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "mixed-small",
          "Status": "Chosen",
          "Reason": null,
          "Seconds": 0.0032249856,
          "Ratio": 1.121674465771258,
          "Error": 1.2068841548771323E-07,
          "MeasuredUtc": "2027-01-01T12:49:30.2708184Z",
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "uniform",
          "Status": "Measured",
          "Reason": null,
          "Seconds": 0.00382372,
          "Ratio": 0.9460378898036467,
          "Error": 1.2068841548771323E-07,
          "MeasuredUtc": "2027-01-01T12:49:30.3454368Z",
          "Crashes": 0,
          "Failures": 0
        }
      ]
    },
    "weight-buffers": {
      "Stamp": "ee3fe9bea4d1daa4",
      "State": "Measured",
      "Chosen": "staging",
      "Prior": "staging",
      "Inputs": null,
      "MeasuredUtc": "2027-01-01T12:49:30.4945286Z",
      "Candidates": [
        {
          "Name": "staging",
          "Status": "Chosen",
          "Reason": null,
          "Seconds": null,
          "Ratio": null,
          "Error": 1.1268287122674152E-07,
          "MeasuredUtc": "2027-01-01T12:49:27.9274521Z",
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "direct",
          "Status": "Gated",
          "Reason": "direct weight buffers need a UMA adapter (an integrated GPU); this one has its own video memory",
          "Seconds": null,
          "Ratio": null,
          "Error": null,
          "MeasuredUtc": null,
          "Crashes": 0,
          "Failures": 0
        }
      ]
    },
    "gdn-lanes": {
      "Stamp": "cd4ecab395652cd5",
      "State": "Measured",
      "Chosen": "lanes8",
      "Prior": "lanes8",
      "Inputs": null,
      "MeasuredUtc": "2027-01-01T12:49:30.8647208Z",
      "Candidates": [
        {
          "Name": "lanes2",
          "Status": "Measured",
          "Reason": null,
          "Seconds": 0.00019549063494050042,
          "Ratio": 1.0089805602912758,
          "Error": 1.1743267931197963E-07,
          "MeasuredUtc": "2027-01-01T12:49:30.5896581Z",
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "lanes4",
          "Status": "Measured",
          "Reason": null,
          "Seconds": 0.000225138064612806,
          "Ratio": 0.8761124011312296,
          "Error": 1.1189477141807318E-07,
          "MeasuredUtc": "2027-01-01T12:49:30.6611204Z",
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "lanes8",
          "Status": "Chosen",
          "Reason": null,
          "Seconds": 0.00019724625037396336,
          "Ratio": 1,
          "Error": 1.0998382302673474E-07,
          "MeasuredUtc": "2027-01-01T12:49:30.7272013Z",
          "Crashes": 0,
          "Failures": 0
        }
      ]
    },
    "attn-tile-shape": {
      "Stamp": "1e66e508c057c7dc",
      "State": "Measured",
      "Chosen": "fp32-half-tq",
      "Prior": "dot2",
      "Inputs": null,
      "MeasuredUtc": "2027-01-01T12:49:32.2361861Z",
      "Candidates": [
        {
          "Name": "fp32",
          "Status": "Measured",
          "Reason": null,
          "Seconds": 0.00594906340692785,
          "Ratio": 1.5628923331796403,
          "Error": 1.8869928651297916E-07,
          "MeasuredUtc": "2027-01-01T12:49:31.1278211Z",
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "fp32-half-tq",
          "Status": "Chosen",
          "Reason": null,
          "Seconds": 0.005082067181043557,
          "Ratio": 1.8295204012588198,
          "Error": 1.8869928651297916E-07,
          "MeasuredUtc": "2027-01-01T12:49:31.2770661Z",
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "dot2",
          "Status": "Measured",
          "Reason": null,
          "Seconds": 0.009297745588287087,
          "Ratio": 1,
          "Error": 7.196578896096631E-05,
          "MeasuredUtc": "2027-01-01T12:49:31.4680911Z",
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "dot2-half-tq",
          "Status": "Measured",
          "Reason": null,
          "Seconds": 0.008116175659205017,
          "Ratio": 1.1455821040223526,
          "Error": 7.196578896096631E-05,
          "MeasuredUtc": "2027-01-01T12:49:31.654338Z",
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "dot2-double-tk",
          "Status": "Measured",
          "Reason": null,
          "Seconds": 0.012079621011697345,
          "Ratio": 0.7697050742969156,
          "Error": 7.196584963970864E-05,
          "MeasuredUtc": "2027-01-01T12:49:31.8826058Z",
          "Crashes": 0,
          "Failures": 0
        }
      ]
    },
    "attn-wave": {
      "Stamp": "e60127adb5eccd8d",
      "State": "Measured",
      "Chosen": "shared",
      "Prior": "shared",
      "Inputs": null,
      "MeasuredUtc": "2027-01-01T12:49:32.2419679Z",
      "Candidates": [
        {
          "Name": "shared",
          "Status": "Chosen",
          "Reason": null,
          "Seconds": null,
          "Ratio": null,
          "Error": 6.721557350925033E-05,
          "MeasuredUtc": "2027-01-01T12:49:27.9655659Z",
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "wave8",
          "Status": "Gated",
          "Reason": "NVIDIA GeForce RTX 3060 cannot pin 8-lane waves (shader model 6.8, lanes 32..32; [WaveSize] needs 6.6 and a lane range that contains it)",
          "Seconds": null,
          "Ratio": null,
          "Error": null,
          "MeasuredUtc": null,
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "wave16",
          "Status": "Gated",
          "Reason": "NVIDIA GeForce RTX 3060 cannot pin 16-lane waves (shader model 6.8, lanes 32..32; [WaveSize] needs 6.6 and a lane range that contains it)",
          "Seconds": null,
          "Ratio": null,
          "Error": null,
          "MeasuredUtc": null,
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "wave32",
          "Status": "Gated",
          "Reason": "every wave has 32 lanes on this device",
          "Seconds": null,
          "Ratio": null,
          "Error": null,
          "MeasuredUtc": null,
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "wave64",
          "Status": "Gated",
          "Reason": "NVIDIA GeForce RTX 3060 cannot pin 64-lane waves (shader model 6.8, lanes 32..32; [WaveSize] needs 6.6 and a lane range that contains it)",
          "Seconds": null,
          "Ratio": null,
          "Error": null,
          "MeasuredUtc": null,
          "Crashes": 0,
          "Failures": 0
        }
      ]
    },
    "attn-prefill": {
      "Stamp": "c01fe357c91f37b3",
      "State": "Measured",
      "Chosen": "own",
      "Prior": "own",
      "Inputs": "attn-tile-shape:fp32-half-tq, attn-wave:shared",
      "MeasuredUtc": "2027-01-01T12:49:32.9106097Z",
      "Candidates": [
        {
          "Name": "own",
          "Status": "Chosen",
          "Reason": null,
          "Seconds": 0.005035925478743306,
          "Ratio": 1,
          "Error": 6.65320794441129E-05,
          "MeasuredUtc": "2027-01-01T12:49:32.4881764Z",
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "dml",
          "Status": "Measured",
          "Reason": null,
          "Seconds": 0.006553952282328579,
          "Ratio": 0.7683799426373109,
          "Error": 0.0005792708246816723,
          "MeasuredUtc": "2027-01-01T12:49:32.7643936Z",
          "Crashes": 0,
          "Failures": 0
        }
      ]
    },
    "dml-gemm": {
      "Stamp": "cdaf32cbcdf3cb99",
      "State": "Measured",
      "Chosen": "dml",
      "Prior": "own",
      "Inputs": null,
      "MeasuredUtc": "2027-01-01T12:49:33.6396645Z",
      "Candidates": [
        {
          "Name": "own",
          "Status": "Measured",
          "Reason": null,
          "Seconds": 0.028606400000000004,
          "Ratio": 1,
          "Error": 3.109651589193109E-07,
          "MeasuredUtc": "2027-01-01T12:49:33.123184Z",
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "dml",
          "Status": "Chosen",
          "Reason": null,
          "Seconds": 0.008175936,
          "Ratio": 3.498853219986067,
          "Error": 0.0018815110970569204,
          "MeasuredUtc": "2027-01-01T12:49:33.3114051Z",
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "dml-nometa",
          "Status": "Measured",
          "Reason": null,
          "Seconds": 0.026387231999999997,
          "Ratio": 1.0841000677903618,
          "Error": 0.00049999757617507,
          "MeasuredUtc": "2027-01-01T12:49:33.4835079Z",
          "Crashes": 0,
          "Failures": 0
        }
      ]
    },
    "dml-gemm-q4": {
      "Stamp": "d4cbd33676edee9d",
      "State": "Measured",
      "Chosen": "own",
      "Prior": "own",
      "Inputs": "gemm-q8:int8",
      "MeasuredUtc": "2027-01-01T12:50:33.7804072Z",
      "Candidates": [
        {
          "Name": "own",
          "Status": "Chosen",
          "Reason": null,
          "Seconds": 0.013821856,
          "Ratio": 1,
          "Error": 8.096220425438576E-08,
          "MeasuredUtc": "2027-01-01T12:50:33.1476097Z",
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "dml",
          "Status": "Blacklisted",
          "Reason": "the device was removed during its check: the device was removed earlier (887A0006); recreate it",
          "Seconds": null,
          "Ratio": null,
          "Error": null,
          "MeasuredUtc": "2027-01-01T12:49:38.7375714Z",
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "dml-nometa",
          "Status": "Measured",
          "Reason": null,
          "Seconds": 0.024017728,
          "Ratio": 0.5754855746555212,
          "Error": 0.0005365812809844106,
          "MeasuredUtc": "2027-01-01T12:50:33.6609283Z",
          "Crashes": 0,
          "Failures": 0
        }
      ]
    },
    "matvec-shape": {
      "Stamp": "bfeba356734ec90b",
      "State": "Measured",
      "Chosen": "rows4",
      "Prior": "rows4",
      "Inputs": null,
      "MeasuredUtc": "2027-01-01T12:50:13.8778456Z",
      "Candidates": [
        {
          "Name": "rows4",
          "Status": "Chosen",
          "Reason": null,
          "Seconds": 0.0005558214711823697,
          "Ratio": 1,
          "Error": 1.5161647817361763E-07,
          "MeasuredUtc": "2027-01-01T12:50:13.6002449Z",
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "rows2",
          "Status": "Measured",
          "Reason": null,
          "Seconds": 0.0010500781100367,
          "Ratio": 0.5293144061092215,
          "Error": 1.5161647817361763E-07,
          "MeasuredUtc": "2027-01-01T12:50:13.710008Z",
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "lanes32",
          "Status": "Measured",
          "Reason": null,
          "Seconds": 0.0006000473837342037,
          "Ratio": 0.9262959663675089,
          "Error": 1.2083469007096574E-07,
          "MeasuredUtc": "2027-01-01T12:50:13.7987028Z",
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "lanes16-rows2",
          "Status": "Gated",
          "Reason": "no reason to expect a gain on Nvidia",
          "Seconds": null,
          "Ratio": null,
          "Error": null,
          "MeasuredUtc": null,
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "sliced",
          "Status": "Gated",
          "Reason": "no reason to expect a gain on Nvidia",
          "Seconds": null,
          "Ratio": null,
          "Error": null,
          "MeasuredUtc": null,
          "Crashes": 0,
          "Failures": 0
        }
      ]
    },
    "matvec-wave": {
      "Stamp": "fbabf39f8766d4ad",
      "State": "Measured",
      "Chosen": "driver",
      "Prior": "driver",
      "Inputs": null,
      "MeasuredUtc": "2027-01-01T12:50:33.7861034Z",
      "Candidates": [
        {
          "Name": "driver",
          "Status": "Chosen",
          "Reason": null,
          "Seconds": null,
          "Ratio": null,
          "Error": 1.5161647817361763E-07,
          "MeasuredUtc": "2027-01-01T12:49:28.0842927Z",
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "wave8",
          "Status": "Gated",
          "Reason": "NVIDIA GeForce RTX 3060 cannot pin 8-lane waves (shader model 6.8, lanes 32..32; [WaveSize] needs 6.6 and a lane range that contains it)",
          "Seconds": null,
          "Ratio": null,
          "Error": null,
          "MeasuredUtc": null,
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "wave16",
          "Status": "Gated",
          "Reason": "NVIDIA GeForce RTX 3060 cannot pin 16-lane waves (shader model 6.8, lanes 32..32; [WaveSize] needs 6.6 and a lane range that contains it)",
          "Seconds": null,
          "Ratio": null,
          "Error": null,
          "MeasuredUtc": null,
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "wave32",
          "Status": "Gated",
          "Reason": "every wave has 32 lanes on this device",
          "Seconds": null,
          "Ratio": null,
          "Error": null,
          "MeasuredUtc": null,
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "wave64",
          "Status": "Gated",
          "Reason": "NVIDIA GeForce RTX 3060 cannot pin 64-lane waves (shader model 6.8, lanes 32..32; [WaveSize] needs 6.6 and a lane range that contains it)",
          "Seconds": null,
          "Ratio": null,
          "Error": null,
          "MeasuredUtc": null,
          "Crashes": 0,
          "Failures": 0
        }
      ]
    },
    "int8-gemm-tiles": {
      "Stamp": "a8da91002ef1145a",
      "State": "Measured",
      "Chosen": "split16",
      "Prior": "split16",
      "Inputs": "gemm-q4k:int8, gemm-q8:int8",
      "MeasuredUtc": "2027-01-01T12:50:15.0038207Z",
      "Candidates": [
        {
          "Name": "split16",
          "Status": "Chosen",
          "Reason": null,
          "Seconds": 0.007622848,
          "Ratio": 1,
          "Error": 1.6020390558962257E-07,
          "MeasuredUtc": "2027-01-01T12:50:14.7027561Z",
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "split16-long",
          "Status": "Measured",
          "Reason": null,
          "Seconds": 0.009488384,
          "Ratio": 0.8033873839844592,
          "Error": 1.6020390558962257E-07,
          "MeasuredUtc": "2027-01-01T12:50:14.8173862Z",
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "split8",
          "Status": "Measured",
          "Reason": null,
          "Seconds": 0.007564208,
          "Ratio": 1.0077522987205005,
          "Error": 1.8869395494550161E-07,
          "MeasuredUtc": "2027-01-01T12:50:14.9187151Z",
          "Crashes": 0,
          "Failures": 0
        }
      ]
    },
    "fp32-gemm-tiles": {
      "Stamp": "6c57daeacb6be8c4",
      "State": "Measured",
      "Chosen": "groupshared",
      "Prior": "groupshared",
      "Inputs": "gemm-q4k:int8, gemm-q6k:int8, gemm-q8:int8",
      "MeasuredUtc": "2027-01-01T12:50:33.7863795Z",
      "Candidates": [
        {
          "Name": "groupshared",
          "Status": "Chosen",
          "Reason": null,
          "Seconds": null,
          "Ratio": null,
          "Error": 3.0388741296224424E-07,
          "MeasuredUtc": "2027-01-01T12:49:28.1657868Z",
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "wave16",
          "Status": "Gated",
          "Reason": "needs waves of exactly 16 lanes; the device runs 32..32",
          "Seconds": null,
          "Ratio": null,
          "Error": null,
          "MeasuredUtc": null,
          "Crashes": 0,
          "Failures": 0
        }
      ]
    },
    "decode-readback": {
      "Stamp": "2f5444a512907d8e",
      "State": "Measured",
      "Chosen": "copies",
      "Prior": "copies",
      "Inputs": null,
      "MeasuredUtc": "2027-01-01T12:50:15.8050842Z",
      "Candidates": [
        {
          "Name": "copies",
          "Status": "Chosen",
          "Reason": null,
          "Seconds": 0.00013162916666666668,
          "Ratio": 1,
          "Error": 0,
          "MeasuredUtc": "2027-01-01T12:50:15.6613647Z",
          "Crashes": 0,
          "Failures": 0
        },
        {
          "Name": "direct",
          "Status": "Measured",
          "Reason": null,
          "Seconds": 0.00012569375,
          "Ratio": 1.0472212553660518,
          "Error": 0,
          "MeasuredUtc": "2027-01-01T12:50:15.7451979Z",
          "Crashes": 0,
          "Failures": 0
        }
      ]
    }
  }
}
```

</details>

### Search

| Key | Value | Model | Mode, runs | Metric | Change | Verdict |
|---|---|---|---|---|---|---|
| `gpu-compute-units` | `14` | qwen3-8b-q4_k_m | chat, 3 | prefill tok/s | -1.7% | noise |
| `gpu-compute-units` | `14` | qwen3-8b-q4_k_m | chat, 3 | decode tok/s | +0.0% | noise |
| `gpu-compute-units` | `56` | qwen3-8b-q4_k_m | chat, 3 | prefill tok/s | -0.0% | noise |
| `gpu-compute-units` | `56` | qwen3-8b-q4_k_m | chat, 3 | decode tok/s | -0.0% | noise |
| `gpu-layers-per-submit` | `1` | qwen3-8b-q4_k_m | chat, 3 | prefill tok/s | -0.0% | noise |
| `gpu-layers-per-submit` | `1` | qwen3-8b-q4_k_m | chat, 3 | decode tok/s | -0.0% | noise |
| `gpu-layers-per-submit` | `2` | qwen3-8b-q4_k_m | chat, 3 | prefill tok/s | +0.1% | noise |
| `gpu-layers-per-submit` | `2` | qwen3-8b-q4_k_m | chat, 3 | decode tok/s | -0.0% | noise |
| `gpu-layers-per-submit` | `8` | qwen3-8b-q4_k_m | chat, 3 | prefill tok/s | -0.2% | noise |
| `gpu-layers-per-submit` | `8` | qwen3-8b-q4_k_m | chat, 3 | decode tok/s | -0.1% | noise |
| `gpu-layers-per-submit` | `16` | qwen3-8b-q4_k_m | chat, 3 | prefill tok/s | -0.3% | noise |
| `gpu-layers-per-submit` | `16` | qwen3-8b-q4_k_m | chat, 3 | decode tok/s | -0.3% | noise |
| `gpu-frame-spin-us` | `0` | qwen3-8b-q4_k_m | chat, 3 | prefill tok/s | +0.4% | noise |
| `gpu-frame-spin-us` | `0` | qwen3-8b-q4_k_m | chat, 3 | decode tok/s | -0.2% | noise |
| `gpu-frame-spin-us` | `100` | qwen3-8b-q4_k_m | chat, 3 | prefill tok/s | -1.5% | noise |
| `gpu-frame-spin-us` | `100` | qwen3-8b-q4_k_m | chat, 3 | decode tok/s | -0.0% | noise |
| `gpu-frame-spin-us` | `2000` | qwen3-8b-q4_k_m | chat, 3 | prefill tok/s | -0.4% | noise |
| `gpu-frame-spin-us` | `2000` | qwen3-8b-q4_k_m | chat, 3 | decode tok/s | +0.0% | noise |
| `prefill-batch` | `128` | qwen3-8b-q4_k_m | chat, 3 | prefill tok/s | -4.6% | slower |
| `prefill-batch` | `128` | qwen3-8b-q4_k_m | chat, 3 | decode tok/s | +0.1% | noise |
| `prefill-batch` | `256` | qwen3-8b-q4_k_m | chat, 3 | prefill tok/s | -3.2% | slower |
| `prefill-batch` | `256` | qwen3-8b-q4_k_m | chat, 3 | decode tok/s | +0.1% | noise |
| `kernel` | `matvec-shape:rows2` | qwen3-8b-q4_k_m | chat, 3 | prefill tok/s | -0.1% | noise |
| `kernel` | `matvec-shape:rows2` | qwen3-8b-q4_k_m | chat, 3 | decode tok/s | -43.7% | slower |
| `kernel` | `matvec-shape:lanes32` | qwen3-8b-q4_k_m | chat, 3 | prefill tok/s | -1.7% | noise |
| `kernel` | `matvec-shape:lanes32` | qwen3-8b-q4_k_m | chat, 3 | decode tok/s | -2.9% | noise |
| `kernel` | `wave-reduction:tree` | qwen3-8b-q4_k_m | chat, 3 | prefill tok/s | +0.3% | noise |
| `kernel` | `wave-reduction:tree` | qwen3-8b-q4_k_m | chat, 3 | decode tok/s | -0.7% | noise |
| `kernel` | `gemm-*:fp32` | qwen3-8b-q4_k_m | chat, 3 | prefill tok/s | -46.5% | slower |
| `kernel` | `gemm-*:fp32` | qwen3-8b-q4_k_m | chat, 3 | decode tok/s | -0.0% | noise |
| `kernel` | `int8-gemm-tiles:split8` | qwen3-8b-q4_k_m | chat, 3 | prefill tok/s | -0.9% | noise |
| `kernel` | `int8-gemm-tiles:split8` | qwen3-8b-q4_k_m | chat, 3 | decode tok/s | +0.1% | noise |
| `kernel` | `int8-gemm-tiles:split16-long` | qwen3-8b-q4_k_m | chat, 3 | prefill tok/s | -12.5% | slower |
| `kernel` | `int8-gemm-tiles:split16-long` | qwen3-8b-q4_k_m | chat, 3 | decode tok/s | +0.0% | noise |
| `kernel` | `attn-prefill:dml` | qwen3-8b-q4_k_m | ctx, 3 | prefill tok/s to 1K | +0.1% | noise |
| `kernel` | `attn-prefill:dml` | qwen3-8b-q4_k_m | ctx, 3 | decode tok/s at 1K | -0.0% | noise |
| `kernel` | `attn-prefill:dml` | qwen3-8b-q4_k_m | ctx, 3 | prefill tok/s to 4K | -12.0% | slower |
| `kernel` | `attn-prefill:dml` | qwen3-8b-q4_k_m | ctx, 3 | decode tok/s at 4K | +0.1% | noise |
| `kernel` | `attn-prefill:dml` | qwen3-8b-q4_k_m | ctx, 3 | prefill tok/s to 8K | -20.3% | slower |
| `kernel` | `attn-prefill:dml` | qwen3-8b-q4_k_m | ctx, 3 | decode tok/s at 8K | +0.2% | noise |
| `attn-tile` | `off` | qwen3-8b-q4_k_m | ctx, 3 | prefill tok/s to 1K | +0.4% | noise |
| `attn-tile` | `off` | qwen3-8b-q4_k_m | ctx, 3 | decode tok/s at 1K | +0.2% | noise |
| `attn-tile` | `off` | qwen3-8b-q4_k_m | ctx, 3 | prefill tok/s to 4K | -21.6% | slower |
| `attn-tile` | `off` | qwen3-8b-q4_k_m | ctx, 3 | decode tok/s at 4K | -0.1% | noise |
| `attn-tile` | `off` | qwen3-8b-q4_k_m | ctx, 3 | prefill tok/s to 8K | -37.7% | slower |
| `attn-tile` | `off` | qwen3-8b-q4_k_m | ctx, 3 | decode tok/s at 8K | -0.0% | noise |
| `super-batch` | `off` | qwen3-30b-a3b-q4_k_m | chat, 3 | prefill tok/s | -0.7% | noise |
| `super-batch` | `off` | qwen3-30b-a3b-q4_k_m | chat, 3 | decode tok/s | +0.5% | noise |
| `super-batch` | `2048` | qwen3-30b-a3b-q4_k_m | chat, 3 | prefill tok/s | +0.1% | noise |
| `super-batch` | `2048` | qwen3-30b-a3b-q4_k_m | chat, 3 | decode tok/s | +0.2% | noise |
| `super-batch` | `8192` | qwen3-30b-a3b-q4_k_m | chat, 3 | prefill tok/s | +1.0% | noise |
| `super-batch` | `8192` | qwen3-30b-a3b-q4_k_m | chat, 3 | decode tok/s | +0.0% | noise |
| `prefill-batch` | `2048` | qwen3-30b-a3b-q4_k_m | chat, 3 | prefill tok/s | +0.3% | noise |
| `prefill-batch` | `2048` | qwen3-30b-a3b-q4_k_m | chat, 3 | decode tok/s | +0.8% | noise |
| `prefill-pass-experts` | `8` | qwen3-30b-a3b-q4_k_m | chat, 3 | prefill tok/s | +3.6% | faster |
| `prefill-pass-experts` | `8` | qwen3-30b-a3b-q4_k_m | chat, 3 | decode tok/s | +0.0% | noise |
| `prefill-pass-experts` | `16` | qwen3-30b-a3b-q4_k_m | chat, 3 | prefill tok/s | +1.7% | noise |
| `prefill-pass-experts` | `16` | qwen3-30b-a3b-q4_k_m | chat, 3 | decode tok/s | +0.5% | noise |
| `prefill-pass-experts` | `48` | qwen3-30b-a3b-q4_k_m | chat, 3 | prefill tok/s | -4.2% | slower |
| `prefill-pass-experts` | `48` | qwen3-30b-a3b-q4_k_m | chat, 3 | decode tok/s | -0.1% | noise |
| `copy-queue` | `off` | qwen3-30b-a3b-q4_k_m | chat, 3 | prefill tok/s | -1.3% | noise |
| `copy-queue` | `off` | qwen3-30b-a3b-q4_k_m | chat, 3 | decode tok/s | -4.2% | slower |
| `decode-miss` | `upload` | qwen3-30b-a3b-q4_k_m | chat, 3 | prefill tok/s | -0.7% | noise |
| `decode-miss` | `upload` | qwen3-30b-a3b-q4_k_m | chat, 3 | decode tok/s | -20.3% | noise |
| `prefill-miss` | `cpu` | qwen3-30b-a3b-q4_k_m | chat, 3 | prefill tok/s | -56.4% | slower |
| `prefill-miss` | `cpu` | qwen3-30b-a3b-q4_k_m | chat, 3 | decode tok/s | -8.9% | slower |
| `expert-lru` | `layer` | qwen3-30b-a3b-q4_k_m | chat, 3 | prefill tok/s | -0.5% | noise |
| `expert-lru` | `layer` | qwen3-30b-a3b-q4_k_m | chat, 3 | decode tok/s | +3.0% | noise |
| `expert-lru` | `global` | qwen3-30b-a3b-q4_k_m | chat, 3 | prefill tok/s | +0.4% | noise |
| `expert-lru` | `global` | qwen3-30b-a3b-q4_k_m | chat, 3 | decode tok/s | +0.2% | noise |
| `decode-copies` | `inline` | qwen3-30b-a3b-q4_k_m | chat, 3 | prefill tok/s | -0.1% | noise |
| `decode-copies` | `inline` | qwen3-30b-a3b-q4_k_m | chat, 3 | decode tok/s | -5.0% | slower |
| `kernel` | `decode-readback:direct` | qwen3-30b-a3b-q4_k_m | chat, 3 | prefill tok/s | -0.1% | noise |
| `kernel` | `decode-readback:direct` | qwen3-30b-a3b-q4_k_m | chat, 3 | decode tok/s | +2.6% | noise |
| `decode-admit` | `off` | qwen3-30b-a3b-q4_k_m | chat, 3 | prefill tok/s | +1.2% | noise |
| `decode-admit` | `off` | qwen3-30b-a3b-q4_k_m | chat, 3 | decode tok/s | +0.1% | noise |
| `decode-admit` | `64` | qwen3-30b-a3b-q4_k_m | chat, 3 | prefill tok/s | +0.0% | noise |
| `decode-admit` | `64` | qwen3-30b-a3b-q4_k_m | chat, 3 | decode tok/s | +0.1% | noise |
| `decode-admit` | `512` | qwen3-30b-a3b-q4_k_m | chat, 3 | prefill tok/s | -0.3% | noise |
| `decode-admit` | `512` | qwen3-30b-a3b-q4_k_m | chat, 3 | decode tok/s | +0.2% | noise |
| `decode-uploads` | `0` | qwen3-30b-a3b-q4_k_m | chat, 3 | prefill tok/s | +0.1% | noise |
| `decode-uploads` | `0` | qwen3-30b-a3b-q4_k_m | chat, 3 | decode tok/s | -23.9% | slower |
| `decode-uploads` | `2` | qwen3-30b-a3b-q4_k_m | chat, 3 | prefill tok/s | -0.3% | noise |
| `decode-uploads` | `2` | qwen3-30b-a3b-q4_k_m | chat, 3 | decode tok/s | -0.5% | noise |
| `kernel` | `expert-tiles:mixed` | qwen3-30b-a3b-q4_k_m | chat, 3 | prefill tok/s | +0.3% | noise |
| `kernel` | `expert-tiles:mixed` | qwen3-30b-a3b-q4_k_m | chat, 3 | decode tok/s | -0.0% | noise |
| `gpu-layers-per-submit` | `8` | qwen3-30b-a3b-q4_k_m | chat, 3 | prefill tok/s | -0.3% | noise |
| `gpu-layers-per-submit` | `8` | qwen3-30b-a3b-q4_k_m | chat, 3 | decode tok/s | +0.5% | noise |
| `kernel` | `attn-prefill:dml` | qwen3-30b-a3b-q4_k_m | ctx, 3 | prefill tok/s to 1K | +1.7% | noise |
| `kernel` | `attn-prefill:dml` | qwen3-30b-a3b-q4_k_m | ctx, 3 | decode tok/s at 1K | +0.0% | noise |
| `kernel` | `attn-prefill:dml` | qwen3-30b-a3b-q4_k_m | ctx, 3 | prefill tok/s to 4K | -23.8% | slower |
| `kernel` | `attn-prefill:dml` | qwen3-30b-a3b-q4_k_m | ctx, 3 | decode tok/s at 4K | -0.4% | noise |
| `kernel` | `attn-prefill:dml` | qwen3-30b-a3b-q4_k_m | ctx, 3 | prefill tok/s to 8K | -28.0% | slower |
| `kernel` | `attn-prefill:dml` | qwen3-30b-a3b-q4_k_m | ctx, 3 | decode tok/s at 8K | -0.2% | noise |
| `prefill-pass-experts` | `8` | qwen3-30b-a3b-q4_k_m | chat, 5 | prefill tok/s | +2.9% | noise |
| `prefill-pass-experts` | `8` | qwen3-30b-a3b-q4_k_m | chat, 5 | decode tok/s | +0.3% | noise |
| `expert-lru` | `layer` | qwen3-30b-a3b-q4_k_m | chat, 5 | prefill tok/s | -0.1% | noise |
| `expert-lru` | `layer` | qwen3-30b-a3b-q4_k_m | chat, 5 | decode tok/s | +3.1% | faster |
| `prefill-pass-experts` | `8` | qwen3-30b-a3b-q4_k_m | ctx, 3 | prefill tok/s to 1K | +3.4% | faster |
| `prefill-pass-experts` | `8` | qwen3-30b-a3b-q4_k_m | ctx, 3 | decode tok/s at 1K | -0.5% | noise |
| `prefill-pass-experts` | `8` | qwen3-30b-a3b-q4_k_m | ctx, 3 | prefill tok/s to 4K | -0.4% | noise |
| `prefill-pass-experts` | `8` | qwen3-30b-a3b-q4_k_m | ctx, 3 | decode tok/s at 4K | -0.2% | noise |
| `prefill-pass-experts` | `8` | qwen3-30b-a3b-q4_k_m | ctx, 3 | prefill tok/s to 8K | -0.3% | noise |
| `prefill-pass-experts` | `8` | qwen3-30b-a3b-q4_k_m | ctx, 3 | decode tok/s at 8K | -0.5% | noise |

### Change

None.

### GPU microbenchmarks

<details><summary>GpuBench output</summary>

```
===== GpuBench matvec gemm
# NVIDIA GeForce RTX 3060, shader model Model6_8, int8 GEMMs on

| type | shape | MiB | copies | µs/matvec | GB/s cold |
|---|---|---|---|---|---|
| Q4_K | q/o 4096x4096 | 9.0 | 57 | 104.4 | 90 |
| Q4_K | k/v 1024x4096 | 2.2 | 64 | 27.3 | 86 |
| Q4_K | gate/up 12288x4096 | 27.0 | 19 | 298.2 | 95 |
| Q4_K | down 4096x12288 | 27.0 | 19 | 304.4 | 93 |
| Q4_K | head 151936x4096 | 333.8 | 2 | 3636.9 | 96 |
| Q6_K | q/o 4096x4096 | 13.1 | 40 | 73.2 | 188 |
| Q6_K | k/v 1024x4096 | 3.3 | 64 | 23.4 | 147 |
| Q6_K | gate/up 12288x4096 | 39.4 | 14 | 193.2 | 214 |
| Q6_K | down 4096x12288 | 39.4 | 14 | 195.3 | 211 |
| Q6_K | head 151936x4096 | 486.9 | 2 | 2242.4 | 228 |
| Q8_0 | q/o 4096x4096 | 17.0 | 31 | 108.6 | 164 |
| Q8_0 | k/v 1024x4096 | 4.2 | 64 | 32.9 | 135 |
| Q8_0 | gate/up 12288x4096 | 51.0 | 11 | 309.3 | 173 |
| Q8_0 | down 4096x12288 | 51.0 | 11 | 313.7 | 170 |
| Q8_0 | head 151936x4096 | 630.6 | 2 | 3744.6 | 177 |
| F16 | q/o 4096x4096 | 32.0 | 17 | 441.7 | 76 |
| F16 | k/v 1024x4096 | 8.0 | 64 | 112.7 | 74 |
| F16 | gate/up 12288x4096 | 96.0 | 6 | 1316.0 | 76 |
| F16 | down 4096x12288 | 96.0 | 6 | 1256.4 | 80 |

| type | shape | M | ms | TFLOPS |
|---|---|---|---|---|
| Q4_K | q/o 4096x4096 | 512 | 2.064 | 8.32 |
| Q4_K | k/v 1024x4096 | 512 | 0.565 | 7.60 |
| Q4_K | gate/up 12288x4096 | 512 | 5.841 | 8.82 |
| Q4_K | down 4096x12288 | 512 | 5.917 | 8.71 |
| Q6_K | q/o 4096x4096 | 512 | 2.098 | 8.19 |
| Q6_K | k/v 1024x4096 | 512 | 0.558 | 7.70 |
| Q6_K | gate/up 12288x4096 | 512 | 6.057 | 8.51 |
| Q6_K | down 4096x12288 | 512 | 6.191 | 8.33 |
| Q8_0 | q/o 4096x4096 | 512 | 1.980 | 8.68 |
| Q8_0 | k/v 1024x4096 | 512 | 0.578 | 7.44 |
| Q8_0 | gate/up 12288x4096 | 512 | 5.616 | 9.18 |
| Q8_0 | down 4096x12288 | 512 | 5.675 | 9.08 |
| F16 | q/o 4096x4096 | 512 | 3.921 | 4.38 |
| F16 | k/v 1024x4096 | 512 | 1.087 | 3.95 |
| F16 | gate/up 12288x4096 | 512 | 10.975 | 4.70 |
| F16 | down 4096x12288 | 512 | 11.428 | 4.51 |

(exit 0)

===== GpuBench dmlinfo dmlsweep --rows 64,128,256 --keys 1024,2048,4096,8192 --models 8B
# NVIDIA GeForce RTX 3060, shader model Model6_8, int8 GEMMs on
DirectML.dll 1.15.2+240822-1847.1.1.15.2.2b1544e
highest feature level: Level6_4
tensor data types: Float32=y Float16=y Uint32=y Uint16=y Uint8=y Int32=y Int16=y Int8=y Float64=y Uint64=y Int64=y Uint4=y Int4=y

| operator probe | result |
|---|---|
| GEMM Float16 [16x512]x[256x512]^T | ok (temp 32 KiB, persistent 0 KiB) |
| GEMM Float32 [16x512]x[256x512]^T | ok (temp 64 KiB, persistent 0 KiB) |
| Dequantize Int8 [256x512], fp16 scale per 32 (block-wise) | ok (temp 0 KiB, persistent 0 KiB) |
| Dequantize Int8, fp16 scale + Int8 zero point per 32 | ok (temp 0 KiB, persistent 0 KiB) |
| Dequantize Uint8 [256x512], fp16 scale per 32 (block-wise) | ok (temp 0 KiB, persistent 0 KiB) |
| Dequantize Uint8, fp16 scale + Uint8 zero point per 32 | ok (temp 0 KiB, persistent 0 KiB) |
| Dequantize Int4 [256x512], fp16 scale per 32 (block-wise) | ok (temp 0 KiB, persistent 0 KiB) |
| Dequantize Int4, fp16 scale + Int4 zero point per 32 | ok (temp 0 KiB, persistent 0 KiB) |
| Dequantize Uint4 [256x512], fp16 scale per 32 (block-wise) | ok (temp 0 KiB, persistent 0 KiB) |
| Dequantize Uint4, fp16 scale + Uint4 zero point per 32 | ok (temp 0 KiB, persistent 0 KiB) |
| Dequantize Uint4, fp16 scale + fp16 zero point per 32 (Q4_K-style min) | FAILS: SharpGenException 80070057 |
| ElementWiseDequantizeLinear Int8, fp16 scale per 32 (broadcast strides) | ok (temp 0 KiB, persistent 0 KiB) |
| MatrixMultiplyInteger Int8 x Int8 -> Int32 | ok (temp 0 KiB, persistent 0 KiB) |
| MultiheadAttention1 fp16, GQA 32/8 heads x128, causal Boolean mask | ok (temp 4864 KiB, persistent 0 KiB) |
| MeanVarianceNormalization2 fp32 (UseMean=false: RMSNorm) | ok (temp 0 KiB, persistent 0 KiB) |
| ActivationSwish fp32 (SiLU) | ok (temp 0 KiB, persistent 0 KiB) |

Not in the Vortice binding (no managed description): MatrixMultiplyIntegerToFloat (FL 6.2), Quantize (FL 6.3), Resample2/3, Fold/Unfold, ActivationHardSwish, QuantizedLinearAveragePooling. No RotaryEmbedding operator exists in DirectML 1.15.

| model | rows | keys | compile ms | temp MiB | temp B/(rows*keys*heads) | persist | own ms | tile ms | own/tile | dml ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.6B | 64 | 1024 | 0 | 25.0 | 25.00 | 0 | - | - | - | - |
| 0.6B | 64 | 2048 | 0 | 49.0 | 24.50 | 0 | - | - | - | - |
| 0.6B | 64 | 4096 | 0 | 97.0 | 24.25 | 0 | - | - | - | - |
| 0.6B | 64 | 8192 | 0 | 193.0 | 24.12 | 0 | - | - | - | - |
| 0.6B | 128 | 1024 | 0 | 38.0 | 19.00 | 0 | - | - | - | - |
| 0.6B | 128 | 2048 | 0 | 74.0 | 18.50 | 0 | - | - | - | - |
| 0.6B | 128 | 4096 | 0 | 146.0 | 18.25 | 0 | - | - | - | - |
| 0.6B | 128 | 8192 | 0 | 290.0 | 18.12 | 0 | - | - | - | - |
| 0.6B | 256 | 1024 | 21 | 64.0 | 16.00 | 0 | - | - | - | - |
| 0.6B | 256 | 2048 | 0 | 124.0 | 15.50 | 0 | - | - | - | - |
| 0.6B | 256 | 4096 | 0 | 244.0 | 15.25 | 0 | - | - | - | - |
| 0.6B | 256 | 8192 | 0 | 484.0 | 15.12 | 0 | - | - | - | - |
| 8B | 64 | 1024 | 0 | 46.0 | 23.00 | 0 | 0.49 | 0.81 | 0.61x | 1.09 |
| 8B | 64 | 2048 | 0 | 90.0 | 22.50 | 0 | 1.55 | 1.59 | 0.98x | 2.15 |
| 8B | 64 | 4096 | 1 | 178.0 | 22.25 | 0 | 3.21 | 3.16 | 1.02x | 4.42 |
| 8B | 64 | 8192 | 0 | 354.0 | 22.12 | 0 | 6.43 | 5.82 | 1.11x | 8.66 |
| 8B | 128 | 1024 | 0 | 72.0 | 18.00 | 0 | 1.44 | 1.42 | 1.02x | 1.91 |
| 8B | 128 | 2048 | 0 | 140.0 | 17.50 | 0 | 3.13 | 2.95 | 1.06x | 3.78 |
| 8B | 128 | 4096 | 0 | 276.0 | 17.25 | 0 | 6.36 | 5.71 | 1.11x | 7.91 |
| 8B | 128 | 8192 | 0 | 548.0 | 17.12 | 0 | 12.56 | 9.55 | 1.32x | 16.36 |
| 8B | 256 | 1024 | 0 | 124.0 | 15.50 | 0 | 2.53 | 2.71 | 0.93x | 2.37 |
| 8B | 256 | 2048 | 0 | 240.0 | 15.00 | 0 | 6.03 | 5.64 | 1.07x | 4.73 |
| 8B | 256 | 4096 | 0 | 472.0 | 14.75 | 0 | 12.28 | 9.47 | 1.30x | 10.10 |
| 8B | 256 | 8192 | 0 | 936.0 | 14.62 | 0 | 24.62 | 17.24 | 1.43x | 21.44 |
| 30B-A3B | 64 | 1024 | 0 | 44.0 | 22.00 | 0 | - | - | - | - |
| 30B-A3B | 64 | 2048 | 0 | 86.0 | 21.50 | 0 | - | - | - | - |
| 30B-A3B | 64 | 4096 | 0 | 170.0 | 21.25 | 0 | - | - | - | - |
| 30B-A3B | 64 | 8192 | 0 | 338.0 | 21.12 | 0 | - | - | - | - |
| 30B-A3B | 128 | 1024 | 0 | 70.0 | 17.50 | 0 | - | - | - | - |
| 30B-A3B | 128 | 2048 | 0 | 136.0 | 17.00 | 0 | - | - | - | - |
| 30B-A3B | 128 | 4096 | 0 | 268.0 | 16.75 | 0 | - | - | - | - |
| 30B-A3B | 128 | 8192 | 0 | 532.0 | 16.62 | 0 | - | - | - | - |
| 30B-A3B | 256 | 1024 | 0 | 122.0 | 15.25 | 0 | - | - | - | - |
| 30B-A3B | 256 | 2048 | 0 | 236.0 | 14.75 | 0 | - | - | - | - |
| 30B-A3B | 256 | 4096 | 0 | 464.0 | 14.50 | 0 | - | - | - | - |
| 30B-A3B | 256 | 8192 | 0 | 920.0 | 14.38 | 0 | - | - | - | - |

(exit 0)

===== GpuBench dmllinear --ms 1,128,512 --models 8B
# NVIDIA GeForce RTX 3060, shader model Model6_8, int8 GEMMs on

### Decode matvec (M = 1), cold weights: µs per call / effective GB/s of the format's bytes

| model | shape | kernel | weight MiB | time | rate | max rel err | DML temp MiB |
|---|---|---|---|---|---|---|---|
| 8B | q/o 4096x4096 | own F16 | 32.0 | 441.7 µs | 76 GB/s | - | - |
| 8B | q/o 4096x4096 | own Q8_0 | 17.0 | 99.8 µs | 179 GB/s | - | - |
| 8B | q/o 4096x4096 | own Q4_K | 9.0 | 104.2 µs | 91 GB/s | - | - |
| 8B | q/o 4096x4096 | DML F16 GEMM (fp32 io) | 32.0 | 104.7 µs | 320 GB/s | 6.2E-003 | 0.0 |
| 8B | q/o 4096x4096 | DML int8/32 dequant+GEMM (fp32 io) | 17.0 | 950.2 µs | 19 GB/s | 5.5E-003 | 32.0 |
| 8B | q/o 4096x4096 | DML uint4/32+zp (Q4_0) dequant+GEMM (fp32 io) | 9.2 | 50.2 µs | 193 GB/s | 2.5E-004 | 0.0 |
| 8B | k/v 1024x4096 | own F16 | 8.0 | 103.7 µs | 81 GB/s | - | - |
| 8B | k/v 1024x4096 | own Q8_0 | 4.2 | 31.0 µs | 144 GB/s | - | - |
| 8B | k/v 1024x4096 | own Q4_K | 2.2 | 28.8 µs | 82 GB/s | - | - |
| 8B | k/v 1024x4096 | DML F16 GEMM (fp32 io) | 8.0 | 33.5 µs | 250 GB/s | 3.3E-004 | 0.0 |
| 8B | k/v 1024x4096 | DML int8/32 dequant+GEMM (fp32 io) | 4.2 | 247.6 µs | 18 GB/s | 2.8E-004 | 8.0 |
| 8B | k/v 1024x4096 | DML uint4/32+zp (Q4_0) dequant+GEMM (fp32 io) | 2.3 | 16.8 µs | 144 GB/s | 2.8E-004 | 0.0 |
| 8B | gate/up 12288x4096 | own F16 | 96.0 | 1205.2 µs | 84 GB/s | - | - |
| 8B | gate/up 12288x4096 | own Q8_0 | 51.0 | 285.9 µs | 187 GB/s | - | - |
| 8B | gate/up 12288x4096 | own Q4_K | 27.0 | 300.3 µs | 94 GB/s | - | - |
| 8B | gate/up 12288x4096 | DML F16 GEMM (fp32 io) | 96.0 | 295.5 µs | 341 GB/s | 4.0E-004 | 0.0 |
| 8B | gate/up 12288x4096 | DML int8/32 dequant+GEMM (fp32 io) | 51.0 | 2825.0 µs | 19 GB/s | 4.5E-004 | 96.0 |
| 8B | gate/up 12288x4096 | DML uint4/32+zp (Q4_0) dequant+GEMM (fp32 io) | 27.8 | 139.0 µs | 209 GB/s | 3.2E-004 | 0.0 |
| 8B | down 4096x12288 | own F16 | 96.0 | 1189.2 µs | 85 GB/s | - | - |
| 8B | down 4096x12288 | own Q8_0 | 51.0 | 295.2 µs | 181 GB/s | - | - |
| 8B | down 4096x12288 | own Q4_K | 27.0 | 301.2 µs | 94 GB/s | - | - |
| 8B | down 4096x12288 | DML F16 GEMM (fp32 io) | 96.0 | 305.6 µs | 329 GB/s | 3.4E-004 | 0.0 |
| 8B | down 4096x12288 | DML int8/32 dequant+GEMM (fp32 io) | 51.0 | 2830.6 µs | 19 GB/s | 4.1E-004 | 96.0 |
| 8B | down 4096x12288 | DML uint4/32+zp (Q4_0) dequant+GEMM (fp32 io) | 27.8 | 134.8 µs | 216 GB/s | 2.7E-004 | 0.0 |

### Prefill GEMM M = 128: ms per call / TFLOPS

| model | shape | kernel | weight MiB | time | rate | max rel err | DML temp MiB |
|---|---|---|---|---|---|---|---|
| 8B | q/o 4096x4096 | own F16 | 32.0 | 0.985 ms | 4.36 TF | - | - |
| 8B | q/o 4096x4096 | own Q8_0 | 17.0 | 0.615 ms | 6.99 TF | - | - |
| 8B | q/o 4096x4096 | own Q4_K | 9.0 | 0.568 ms | 7.56 TF | - | - |
| 8B | q/o 4096x4096 | DML F16 GEMM (fp32 io) | 32.0 | 0.195 ms | 22.00 TF | 6.1E-003 | 2.0 |
| 8B | q/o 4096x4096 | DML int8/32 dequant+GEMM (fp32 io) | 17.0 | 1.016 ms | 4.23 TF | 5.2E-003 | 34.0 |
| 8B | q/o 4096x4096 | DML uint4/32+zp (Q4_0) dequant+GEMM (fp32 io) | 9.2 | 0.324 ms | 13.24 TF | 6.4E-003 | 34.0 |
| 8B | k/v 1024x4096 | own F16 | 8.0 | 0.362 ms | 2.97 TF | - | - |
| 8B | k/v 1024x4096 | own Q8_0 | 4.2 | 0.159 ms | 6.77 TF | - | - |
| 8B | k/v 1024x4096 | own Q4_K | 2.2 | 0.173 ms | 6.20 TF | - | - |
| 8B | k/v 1024x4096 | DML F16 GEMM (fp32 io) | 8.0 | 0.072 ms | 14.83 TF | 5.2E-003 | 1.2 |
| 8B | k/v 1024x4096 | DML int8/32 dequant+GEMM (fp32 io) | 4.2 | 0.279 ms | 3.85 TF | 6.0E-003 | 9.2 |
| 8B | k/v 1024x4096 | DML uint4/32+zp (Q4_0) dequant+GEMM (fp32 io) | 2.3 | 0.107 ms | 10.04 TF | 6.0E-003 | 9.2 |
| 8B | gate/up 12288x4096 | own F16 | 96.0 | 2.941 ms | 4.38 TF | - | - |
| 8B | gate/up 12288x4096 | own Q8_0 | 51.0 | 1.627 ms | 7.92 TF | - | - |
| 8B | gate/up 12288x4096 | own Q4_K | 27.0 | 1.563 ms | 8.25 TF | - | - |
| 8B | gate/up 12288x4096 | DML F16 GEMM (fp32 io) | 96.0 | 0.412 ms | 31.30 TF | 6.3E-003 | 4.0 |
| 8B | gate/up 12288x4096 | DML int8/32 dequant+GEMM (fp32 io) | 51.0 | 2.942 ms | 4.38 TF | 5.9E-003 | 100.0 |
| 8B | gate/up 12288x4096 | DML uint4/32+zp (Q4_0) dequant+GEMM (fp32 io) | 27.8 | 0.802 ms | 16.06 TF | 7.5E-003 | 100.0 |
| 8B | down 4096x12288 | own F16 | 96.0 | 2.672 ms | 4.82 TF | - | - |
| 8B | down 4096x12288 | own Q8_0 | 51.0 | 1.622 ms | 7.94 TF | - | - |
| 8B | down 4096x12288 | own Q4_K | 27.0 | 1.678 ms | 7.68 TF | - | - |
| 8B | down 4096x12288 | DML F16 GEMM (fp32 io) | 96.0 | 0.574 ms | 22.46 TF | 1.0E-002 | 4.0 |
| 8B | down 4096x12288 | DML int8/32 dequant+GEMM (fp32 io) | 51.0 | 3.240 ms | 3.98 TF | 1.7E-002 | 100.0 |
| 8B | down 4096x12288 | DML uint4/32+zp (Q4_0) dequant+GEMM (fp32 io) | 27.8 | 0.955 ms | 13.49 TF | 1.2E-002 | 100.0 |

### Prefill GEMM M = 512: ms per call / TFLOPS

| model | shape | kernel | weight MiB | time | rate | max rel err | DML temp MiB |
|---|---|---|---|---|---|---|---|
| 8B | q/o 4096x4096 | own F16 | 32.0 | 3.655 ms | 4.70 TF | - | - |
| 8B | q/o 4096x4096 | own Q8_0 | 17.0 | 1.984 ms | 8.66 TF | - | - |
| 8B | q/o 4096x4096 | own Q4_K | 9.0 | 2.061 ms | 8.34 TF | - | - |
| 8B | q/o 4096x4096 | DML F16 GEMM (fp32 io) | 32.0 | 0.453 ms | 37.95 TF | 6.4E-003 | 8.0 |
| 8B | q/o 4096x4096 | DML int8/32 dequant+GEMM (fp32 io) | 17.0 | 1.271 ms | 13.52 TF | 6.3E-003 | 40.0 |
| 8B | q/o 4096x4096 | DML uint4/32+zp (Q4_0) dequant+GEMM (fp32 io) | 9.2 | 0.580 ms | 29.60 TF | 9.3E-003 | 40.0 |
| 8B | k/v 1024x4096 | own F16 | 8.0 | 0.985 ms | 4.36 TF | - | - |
| 8B | k/v 1024x4096 | own Q8_0 | 4.2 | 0.576 ms | 7.45 TF | - | - |
| 8B | k/v 1024x4096 | own Q4_K | 2.2 | 0.564 ms | 7.61 TF | - | - |
| 8B | k/v 1024x4096 | DML F16 GEMM (fp32 io) | 8.0 | 0.198 ms | 21.66 TF | 7.6E-003 | 5.0 |
| 8B | k/v 1024x4096 | DML int8/32 dequant+GEMM (fp32 io) | 4.2 | 0.404 ms | 10.62 TF | 6.2E-003 | 13.0 |
| 8B | k/v 1024x4096 | DML uint4/32+zp (Q4_0) dequant+GEMM (fp32 io) | 2.3 | 0.232 ms | 18.51 TF | 4.9E-003 | 13.0 |
| 8B | gate/up 12288x4096 | own F16 | 96.0 | 10.155 ms | 5.08 TF | - | - |
| 8B | gate/up 12288x4096 | own Q8_0 | 51.0 | 5.643 ms | 9.13 TF | - | - |
| 8B | gate/up 12288x4096 | own Q4_K | 27.0 | 5.874 ms | 8.77 TF | - | - |
| 8B | gate/up 12288x4096 | DML F16 GEMM (fp32 io) | 96.0 | 1.214 ms | 42.44 TF | 6.5E-003 | 16.0 |
| 8B | gate/up 12288x4096 | DML int8/32 dequant+GEMM (fp32 io) | 51.0 | 3.823 ms | 13.48 TF | 6.1E-003 | 112.0 |
| 8B | gate/up 12288x4096 | DML uint4/32+zp (Q4_0) dequant+GEMM (fp32 io) | 27.8 | 1.609 ms | 32.04 TF | 6.8E-003 | 112.0 |
| 8B | down 4096x12288 | own F16 | 96.0 | 10.333 ms | 4.99 TF | - | - |
| 8B | down 4096x12288 | own Q8_0 | 51.0 | 5.693 ms | 9.05 TF | - | - |
| 8B | down 4096x12288 | own Q4_K | 27.0 | 5.939 ms | 8.68 TF | - | - |
| 8B | down 4096x12288 | DML F16 GEMM (fp32 io) | 96.0 | 1.251 ms | 41.19 TF | 9.0E-003 | 16.0 |
| 8B | down 4096x12288 | DML int8/32 dequant+GEMM (fp32 io) | 51.0 | 3.852 ms | 13.38 TF | 1.3E-002 | 112.0 |
| 8B | down 4096x12288 | DML uint4/32+zp (Q4_0) dequant+GEMM (fp32 io) | 27.8 | 1.647 ms | 31.30 TF | 1.2E-002 | 112.0 |

(exit 0)

===== GpuBench attntile --models 8B
# NVIDIA GeForce RTX 3060, shader model Model6_8, int8 GEMMs on
| model | rows | keys | kernel | ms | TFLOP/s | x own | max rel diff |
|---|---|---|---|---|---|---|---|
| 8B | 512 | 2048 | grouped | 11.029 | 1.36 | 1.00 | - |
| 8B | 512 | 2048 | tile TQ8 TK32 SK8 DS1 | 5.511 | 2.73 | 2.00 | 1.3E-006 |
| 8B | 512 | 2048 | tile TQ8 TK32 SK8 DS2 | 4.501 | 3.34 | 2.45 | 1.3E-006 |
| 8B | 512 | 2048 | tile TQ8 TK16 SK8 DS1 | 5.881 | 2.56 | 1.88 | 1.3E-006 |
| 8B | 512 | 2048 | tile TQ8 TK64 SK8 DS1 | 5.952 | 2.53 | 1.85 | 1.3E-006 |
| 8B | 512 | 2048 | tile TQ4 TK32 SK8 DS1 | 4.384 | 3.43 | 2.52 | 2.0E-006 |
| 8B | 512 | 2048 | tile TQ8 TK32 SK8 DS1 dot2 | 9.316 | 1.61 | 1.18 | 1.2E-005 |
| 8B | 512 | 2048 | tile TQ8 TK32 SK8 DS2 dot2 | 7.715 | 1.95 | 1.43 | 1.2E-005 |
| 8B | 512 | 2048 | tile TQ8 TK16 SK8 DS1 dot2 | 8.868 | 1.70 | 1.24 | 1.2E-005 |
| 8B | 512 | 2048 | tile TQ8 TK64 SK8 DS1 dot2 | 14.323 | 1.05 | 0.77 | 1.2E-005 |
| 8B | 512 | 2048 | tile TQ4 TK32 SK8 DS1 dot2 | 7.474 | 2.01 | 1.48 | 1.2E-005 |
| 8B | 512 | 8192 | grouped | 47.969 | 1.39 | 1.00 | - |
| 8B | 512 | 8192 | tile TQ8 TK32 SK8 DS1 | 18.550 | 3.59 | 2.59 | 2.9E-006 |
| 8B | 512 | 8192 | tile TQ8 TK32 SK8 DS2 | 17.658 | 3.77 | 2.72 | 2.9E-006 |
| 8B | 512 | 8192 | tile TQ8 TK16 SK8 DS1 | 20.144 | 3.31 | 2.38 | 2.9E-006 |
| 8B | 512 | 8192 | tile TQ8 TK64 SK8 DS1 | 18.194 | 3.66 | 2.64 | 2.9E-006 |
| 8B | 512 | 8192 | tile TQ4 TK32 SK8 DS1 | 18.124 | 3.67 | 2.65 | 5.6E-006 |
| 8B | 512 | 8192 | tile TQ8 TK32 SK8 DS1 dot2 | 32.203 | 2.07 | 1.49 | 7.0E-006 |
| 8B | 512 | 8192 | tile TQ8 TK32 SK8 DS2 dot2 | 31.114 | 2.14 | 1.54 | 7.0E-006 |
| 8B | 512 | 8192 | tile TQ8 TK16 SK8 DS1 dot2 | 33.750 | 1.97 | 1.42 | 7.0E-006 |
| 8B | 512 | 8192 | tile TQ8 TK64 SK8 DS1 dot2 | 56.264 | 1.18 | 0.85 | 6.9E-006 |
| 8B | 512 | 8192 | tile TQ4 TK32 SK8 DS1 dot2 | 31.750 | 2.10 | 1.51 | 8.3E-006 |
| 8B | 512 | 32768 | grouped | 194.813 | 1.40 | 1.00 | - |
| 8B | 512 | 32768 | tile TQ8 TK32 SK8 DS1 | 71.850 | 3.80 | 2.71 | 6.2E-006 |
| 8B | 512 | 32768 | tile TQ8 TK32 SK8 DS2 | 68.979 | 3.95 | 2.82 | 6.3E-006 |
| 8B | 512 | 32768 | tile TQ8 TK16 SK8 DS1 | 79.109 | 3.45 | 2.46 | 6.3E-006 |
| 8B | 512 | 32768 | tile TQ8 TK64 SK8 DS1 | 69.759 | 3.91 | 2.79 | 6.2E-006 |
| 8B | 512 | 32768 | tile TQ4 TK32 SK8 DS1 | 73.882 | 3.69 | 2.64 | 1.7E-005 |
| 8B | 512 | 32768 | tile TQ8 TK32 SK8 DS1 dot2 | 128.254 | 2.13 | 1.52 | 6.9E-006 |
| 8B | 512 | 32768 | tile TQ8 TK32 SK8 DS2 dot2 | 126.506 | 2.16 | 1.54 | 6.8E-006 |
| 8B | 512 | 32768 | tile TQ8 TK16 SK8 DS1 dot2 | 134.959 | 2.02 | 1.44 | 6.8E-006 |
| 8B | 512 | 32768 | tile TQ8 TK64 SK8 DS1 dot2 | 227.205 | 1.20 | 0.86 | 6.9E-006 |
| 8B | 512 | 32768 | tile TQ4 TK32 SK8 DS1 dot2 | 130.458 | 2.09 | 1.49 | 1.7E-005 |

(exit 0)

===== GpuBench predication --json .tune/predication.json
# predication spike: NVIDIA GeForce RTX 3060, driver 32.0.16.2147

## skip: 256 commands per list, GPU ns per command, median (p10-p90) of 51
| command | must run | ran | UAV barrier between | no barrier |
|---|---|---|---|---|
| dispatch | yes | 256/256 | 940 (936-940) | 64 (60-64) |
| predicate from the CPU, taken | yes | 256/256 | 1584 (1564-1604) | 60 (60-64) |
| predicate from the CPU, skipped | no | 0/256 | 624 (596-652) | 56 (56-60) |
| only the high dword set, skipped | no | 0/256 | 624 (600-652) | 56 (56-60) |
| skip-if-zero, taken | yes | 256/256 | 1592 (1564-1600) | 60 (60-64) |
| skip-if-zero, skipped | no | 0/256 | 624 (596-652) | 56 (56-60) |
| predicate from this list, taken | yes | 256/256 | 1591 (1560-1603) | 60 (59-62) |
| predicate from this list, skipped | no | 0/256 | 623 (596-651) | 56 (55-58) |
| word set after SetPredication, taken | yes | 256/256 | 1580 (1560-1600) | 56 (56-56) |
| SetPredication per dispatch, taken | yes | 256/256 | 1464 (1452-1492) | 84 (80-84) |
| SetPredication per dispatch, skipped | no | 0/256 | 584 (560-612) | 80 (76-80) |
| indirect, arguments from this list, taken | yes | 256/256 | 872 (868-872) | 60 (56-60) |
| indirect, arguments from this list, zero | no | 0/256 | 380 (380-388) | 56 (56-60) |
Unhandled exception. System.TimeoutException: GPU work (fence 1460) did not finish within 00:00:10
   at SpikeDevice.WaitEvent(UInt64 fence) in <repo>\tools\GpuBench\SpikeDevice.cs:line 353
   at SpikeDevice.WaitSpin(UInt64 fence) in <repo>\tools\GpuBench\SpikeDevice.cs:line 337
   at SpikeDevice.Time(Action before, Action body, Action after) in <repo>\tools\GpuBench\SpikeDevice.cs:line 380
   at PredicationBench.<>c__DisplayClass18_1.<Skip>g__Measure|40(Boolean barriers, <>c__DisplayClass18_2&) in <repo>\tools\GpuBench\PredicationBench.cs:line 266
   at PredicationBench.Skip() in <repo>\tools\GpuBench\PredicationBench.cs:line 289
   at PredicationBench.RunAll() in <repo>\tools\GpuBench\PredicationBench.cs:line 140
   at PredicationBench.Run(String[] args) in <repo>\tools\GpuBench\PredicationBench.cs:line 70
   at Program.<Main>$(String[] args) in <repo>\tools\GpuBench\Program.cs:line 40

(exit -532462766)

===== GpuBench readback --json .tune/readback.json
# readback spike: NVIDIA GeForce RTX 3060, driver 32.0.16.2147
GetCustomHeapProperties(Readback): WriteBack, L0

## forms: a shader writes 16384 bytes the CPU reads after the fence, 200 times with new values
| buffer | documented | created | wrong words | debug layer |
|---|---|---|---|---|
| custom-writeback-uav | yes | ok | 0 | off |
| custom-writecombine-uav (engine: HostVisible) | yes | ok | 0 | off |
| readback-heap-uav, COPY_DEST | no | 0x80070057 | - | off |
| readback-heap-uav, COMMON | no | 0x80070057 | - | off |
| readback-heap-uav, UNORDERED_ACCESS | no | 0x80070057 | - | off |

## read, qwen3: CPU ns per layer to copy the results to plain memory, median (p10 to p90) of 100
| memory | routing, 128 B | + residual (a hit layer), 8320 B | + residual + norm (a missing layer), 16512 B |
|---|---|---|---|
| readback heap, copied to | 35 (35 to 50) | 279 (267 to 319) | 535 (517 to 554) |
| write-back, shader-written | 17 (15 to 25) | 277 (269 to 300) | 527 (512 to 560) |
| write-combined, shader-written | 219 (215 to 238) | 10061 (9346 to 10802) | 19117 (18677 to 20098) |
| write-combined, streaming loads | 48 (44 to 60) | 1083 (1042 to 1140) | 2044 (2012 to 2360) |

## tail, qwen3: GPU us of a layer's top-k, slot map and readback, 64 in one list, median (p10 to p90) of 31
Support only: in one list every buffer also goes back to the UAV state, which the end of the engine's list does.
| arm | us | beyond none |
|---|---|---|
| no-map | 9.58 (9.41 to 9.78) | -1.44 |
| none | 11.02 (10.85 to 11.17) | 0.00 |
| six | 19.55 (19.23 to 19.66) | 8.53 |
| batched | 18.46 (18.19 to 18.78) | 7.44 |
| four | 17.52 (17.17 to 17.76) | 6.50 |
| three | 14.94 (14.64 to 15.09) | 3.92 |
| one | 14.83 (14.48 to 14.99) | 3.81 |
| direct-wc | 11.55 (11.31 to 11.74) | 0.53 |
| direct-wc-stream | 11.63 (11.47 to 11.82) | 0.61 |
| direct-wb | 11.63 (11.41 to 11.79) | 0.61 |

## chain, qwen3, 0 of 48 layers with misses: 20 rounds x 30 steps per arm, median (p10 to p90)
Layer: 10 x 446 iterations (100 us), then 7 x 444 (65 us); residual 8192 B; 300 us of CPU per layer with misses. "engine": the saving on a step of 11.7 ms.
| arm | copies a step | step ms | record + submit us a layer | wait us | read us | saved us a layer, by round | saved ms a step | engine |
|---|---|---|---|---|---|---|---|---|
| no-map | 0 | 8.97 (8.921 to 9.003) | 46.3 | 139.0 | 0.01 | 14.5 (14 to 15.4) | 0.70 | +6.3% |
| none | 0 | 9.056 (9.02 to 9.096) | 47.1 | 140.0 | 0.01 | 12.7 (12.1 to 13.4) | 0.61 | +5.5% |
| six | 287 | 9.668 (9.608 to 9.719) | 56.2 | 143.0 | 0.55 | 0 (0 to 0) | 0.00 | +0.0% |
| batched | 287 | 9.597 (9.552 to 9.655) | 55.8 | 142.0 | 0.56 | 1.5 (1.2 to 1.6) | 0.07 | +0.6% |
| four | 191 | 9.463 (9.418 to 9.505) | 54.6 | 140.6 | 0.53 | 4.2 (4.1 to 4.4) | 0.20 | +1.8% |
| three | 143 | 9.354 (9.316 to 9.408) | 53.8 | 139.3 | 0.52 | 6.6 (5.9 to 6.7) | 0.32 | +2.8% |
| one | 48 | 9.317 (9.274 to 9.358) | 51.7 | 140.3 | 0.56 | 7.2 (6.8 to 7.6) | 0.35 | +3.0% |
| direct-wc | 0 | 9.105 (9.047 to 9.204) | 48.3 | 120.5 | 19.41 | 11.7 (10.8 to 12.3) | 0.56 | +5.0% |
| direct-wc-stream | 0 | 9.093 (9.058 to 9.139) | 48.1 | 138.4 | 1.44 | 11.9 (11.3 to 12.2) | 0.57 | +5.2% |
| direct-wb | 0 | 9.119 (9.082 to 9.166) | 48.7 | 139.4 | 0.53 | 11.3 (10.8 to 11.6) | 0.54 | +4.9% |
Split: the readback costs 12.7 us a layer (0.61 ms a step), the slot map dispatch 1.8 more.

## chain, qwen3, 3 of 48 layers with misses: 20 rounds x 30 steps per arm, median (p10 to p90)
Layer: 10 x 446 iterations (100 us), then 7 x 444 (65 us); residual 8192 B; 300 us of CPU per layer with misses. "engine": the saving on a step of 11.7 ms.
| arm | copies a step | step ms | record + submit us a layer | wait us | read us | saved us a layer, by round | saved ms a step | engine |
|---|---|---|---|---|---|---|---|---|
| no-map | 0 | 9.865 (9.838 to 9.904) | 46.6 | 138.6 | 0.02 | 15.3 (14.9 to 15.6) | 0.74 | +6.7% |
| none | 0 | 9.956 (9.929 to 9.994) | 47.5 | 139.7 | 0.02 | 13.4 (13.1 to 13.6) | 0.64 | +5.8% |
| six | 287 | 10.596 (10.561 to 10.642) | 56.9 | 143.0 | 0.58 | 0 (0 to 0) | 0.00 | +0.0% |
| batched | 287 | 10.52 (10.484 to 10.572) | 56.4 | 141.9 | 0.59 | 1.5 (1.4 to 2) | 0.07 | +0.6% |
| four | 191 | 10.383 (10.351 to 10.43) | 55.3 | 140.2 | 0.57 | 4.4 (4.2 to 4.7) | 0.21 | +1.9% |
| three | 143 | 10.274 (10.241 to 10.319) | 54.3 | 139.0 | 0.56 | 6.7 (6.5 to 7) | 0.32 | +2.8% |
| one | 48 | 10.231 (10.198 to 10.28) | 52.3 | 140.1 | 0.58 | 7.6 (7.3 to 7.9) | 0.36 | +3.2% |
| direct-wc | 0 | 10.146 (10.086 to 10.228) | 48.9 | 121.5 | 20.57 | 9.5 (8.4 to 10.1) | 0.46 | +4.1% |
| direct-wc-stream | 0 | 10.003 (9.971 to 10.048) | 48.9 | 137.7 | 1.56 | 12.4 (12 to 12.6) | 0.59 | +5.4% |
| direct-wb | 0 | 10.026 (9.989 to 10.075) | 49.0 | 139.0 | 0.56 | 12 (11.6 to 12.1) | 0.57 | +5.2% |
Split: the readback costs 13.4 us a layer (0.64 ms a step), the slot map dispatch 2.0 more.

## read, qwen4: CPU ns per layer to copy the results to plain memory, median (p10 to p90) of 100
| memory | routing, 128 B | + residual (a hit layer), 32896 B | + residual + norm (a missing layer), 41088 B |
|---|---|---|---|
| readback heap, copied to | 17 (15 to 50) | 1227 (1192 to 1269) | 1504 (1465 to 1569) |
| write-back, shader-written | 17 (15 to 27) | 1208 (1192 to 1260) | 1504 (1473 to 1542) |
| write-combined, shader-written | 215 (212 to 225) | 37262 (36579 to 39992) | 46357 (45748 to 47356) |
| write-combined, streaming loads | 48 (46 to 58) | 4052 (4000 to 4296) | 5040 (5004 to 5638) |

## tail, qwen4: GPU us of a layer's top-k, slot map and readback, 64 in one list, median (p10 to p90) of 31
Support only: in one list every buffer also goes back to the UAV state, which the end of the engine's list does.
| arm | us | beyond none |
|---|---|---|
| no-map | 9.63 (9.49 to 9.86) | -1.47 |
| none | 11.1 (10.93 to 11.25) | 0.00 |
| six | 20.74 (20 to 21.17) | 9.63 |
| batched | 19.42 (18.78 to 19.89) | 8.32 |
| four | 18.94 (18.26 to 19.12) | 7.84 |
| three | 16.43 (15.71 to 16.7) | 5.33 |
| one | 16.03 (15.57 to 16.43) | 4.93 |
| direct-wc | 11.66 (11.38 to 11.86) | 0.56 |
| direct-wc-stream | 11.71 (11.49 to 11.89) | 0.61 |
| direct-wb | 11.66 (11.47 to 11.89) | 0.56 |

## chain, qwen4, 0 of 40 layers with misses: 20 rounds x 30 steps per arm, median (p10 to p90)
Layer: 10 x 1190 iterations (220 us), then 7 x 656 (90 us); residual 32768 B; 300 us of CPU per layer with misses. "engine": the saving on a step of 15 ms.
| arm | copies a step | step ms | record + submit us a layer | wait us | read us | saved us a layer, by round | saved ms a step | engine |
|---|---|---|---|---|---|---|---|---|
| no-map | 0 | 13.672 (13.611 to 13.707) | 47.5 | 291.7 | 0.02 | 16.6 (16.2 to 17.1) | 0.67 | +4.6% |
| none | 0 | 13.761 (13.698 to 13.812) | 48.1 | 293.6 | 0.02 | 14.5 (13.9 to 14.7) | 0.58 | +4.0% |
| six | 239 | 14.337 (14.258 to 14.403) | 60.2 | 293.9 | 1.63 | 0 (0 to 0) | 0.00 | +0.0% |
| batched | 239 | 14.257 (14.181 to 14.31) | 59.7 | 292.4 | 1.64 | 2 (1.6 to 2.5) | 0.08 | +0.5% |
| four | 159 | 14.139 (14.062 to 14.191) | 58.8 | 290.5 | 1.64 | 4.9 (4.5 to 5.6) | 0.19 | +1.3% |
| three | 119 | 14.055 (13.986 to 14.113) | 57.9 | 289.2 | 1.69 | 7 (6.4 to 7.4) | 0.28 | +1.9% |
| one | 40 | 14.026 (13.953 to 14.08) | 55.6 | 290.9 | 1.60 | 7.8 (7.2 to 8.5) | 0.31 | +2.1% |
| direct-wc | 0 | 14.294 (14.028 to 14.607) | 53.0 | 252.8 | 48.71 | 1 (-5.8 to 6.7) | 0.04 | +0.3% |
| direct-wc-stream | 0 | 13.798 (13.731 to 13.844) | 51.7 | 282.3 | 8.17 | 13.4 (12.8 to 13.9) | 0.54 | +3.7% |
| direct-wb | 0 | 13.863 (13.808 to 13.93) | 51.5 | 290.8 | 1.76 | 11.8 (11 to 12.2) | 0.47 | +3.2% |
Split: the readback costs 14.5 us a layer (0.58 ms a step), the slot map dispatch 2.2 more.

## chain, qwen4, 2 of 40 layers with misses: 20 rounds x 30 steps per arm, median (p10 to p90)
Layer: 10 x 1190 iterations (220 us), then 7 x 656 (90 us); residual 32768 B; 300 us of CPU per layer with misses. "engine": the saving on a step of 15 ms.
| arm | copies a step | step ms | record + submit us a layer | wait us | read us | saved us a layer, by round | saved ms a step | engine |
|---|---|---|---|---|---|---|---|---|
| no-map | 0 | 14.193 (14.166 to 14.26) | 47.4 | 290.2 | 0.02 | 17.1 (16.5 to 17.7) | 0.68 | +4.8% |
| none | 0 | 14.274 (14.247 to 14.334) | 47.9 | 291.8 | 0.01 | 15.1 (14.4 to 16) | 0.60 | +4.2% |
| six | 239 | 14.877 (14.834 to 15.016) | 60.8 | 292.6 | 1.64 | 0 (0 to 0) | 0.00 | +0.0% |
| batched | 239 | 14.802 (14.759 to 15.106) | 60.9 | 291.0 | 1.67 | 1.9 (1.4 to 2.5) | 0.07 | +0.5% |
| four | 159 | 14.684 (14.644 to 14.871) | 59.9 | 289.2 | 1.66 | 4.9 (4.1 to 5.4) | 0.19 | +1.3% |
| three | 119 | 14.595 (14.561 to 14.669) | 58.7 | 287.6 | 1.66 | 6.9 (6.6 to 7.4) | 0.28 | +1.9% |
| one | 40 | 14.561 (14.529 to 14.617) | 57.0 | 288.4 | 1.62 | 7.8 (7.4 to 8.4) | 0.31 | +2.1% |
| direct-wc | 0 | 15.061 (14.781 to 15.319) | 54.0 | 253.3 | 51.66 | -3.6 (-8.7 to 4.2) | -0.14 | -0.9% |
| direct-wc-stream | 0 | 14.339 (14.308 to 14.415) | 51.9 | 281.3 | 8.26 | 13.4 (12.9 to 14.1) | 0.54 | +3.7% |
| direct-wb | 0 | 14.409 (14.36 to 14.582) | 52.1 | 289.7 | 1.71 | 11.7 (11.3 to 12) | 0.47 | +3.2% |
Split: the readback costs 15.1 us a layer (0.60 ms a step), the slot map dispatch 2.0 more.

## verdict
- qwen3, 0 of 48 layers with misses: the readback costs 12.7 us a layer (0.61 ms a step), the slot map dispatch 1.8 more
- qwen3, 0 of 48 layers with misses: batched: saves 1.5 (1.2 to 1.6) us a layer, gate 2: below the gate
- qwen3, 0 of 48 layers with misses: four: saves 4.2 (4.1 to 4.4) us a layer, gate 4: GO
- qwen3, 0 of 48 layers with misses: three: saves 6.6 (5.9 to 6.7) us a layer, gate 4: GO
- qwen3, 0 of 48 layers with misses: one: saves 7.2 (6.8 to 7.6) us a layer, gate 8: below the gate
- qwen3, 0 of 48 layers with misses: direct-wc: saves 11.7 (10.8 to 12.3) us a layer, gate 8: GO
- qwen3, 0 of 48 layers with misses: direct-wc-stream: saves 11.9 (11.3 to 12.2) us a layer, gate 8: GO
- qwen3, 0 of 48 layers with misses: direct-wb: saves 11.3 (10.8 to 11.6) us a layer, gate 8: GO
- qwen3, 3 of 48 layers with misses: the readback costs 13.4 us a layer (0.64 ms a step), the slot map dispatch 2.0 more
- qwen3, 3 of 48 layers with misses: batched: saves 1.5 (1.4 to 2) us a layer, gate 2: below the gate
- qwen3, 3 of 48 layers with misses: four: saves 4.4 (4.2 to 4.7) us a layer, gate 4: GO
- qwen3, 3 of 48 layers with misses: three: saves 6.7 (6.5 to 7) us a layer, gate 4: GO
- qwen3, 3 of 48 layers with misses: one: saves 7.6 (7.3 to 7.9) us a layer, gate 8: below the gate
- qwen3, 3 of 48 layers with misses: direct-wc: saves 9.5 (8.4 to 10.1) us a layer, gate 8: passes, but NO: less than 2 us better than "one"
- qwen3, 3 of 48 layers with misses: direct-wc-stream: saves 12.4 (12 to 12.6) us a layer, gate 8: GO
- qwen3, 3 of 48 layers with misses: direct-wb: saves 12 (11.6 to 12.1) us a layer, gate 8: GO
- qwen4, 0 of 40 layers with misses: the readback costs 14.5 us a layer (0.58 ms a step), the slot map dispatch 2.2 more
- qwen4, 0 of 40 layers with misses: batched: saves 2 (1.6 to 2.5) us a layer, gate 2: below the gate
- qwen4, 0 of 40 layers with misses: four: saves 4.9 (4.5 to 5.6) us a layer, gate 4: GO
- qwen4, 0 of 40 layers with misses: three: saves 7 (6.4 to 7.4) us a layer, gate 4: GO
- qwen4, 0 of 40 layers with misses: one: saves 7.8 (7.2 to 8.5) us a layer, gate 8: below the gate
- qwen4, 0 of 40 layers with misses: direct-wc: saves 1 (-5.8 to 6.7) us a layer, gate 8: NO
- qwen4, 0 of 40 layers with misses: direct-wc-stream: saves 13.4 (12.8 to 13.9) us a layer, gate 8: GO
- qwen4, 0 of 40 layers with misses: direct-wb: saves 11.8 (11 to 12.2) us a layer, gate 8: GO
- qwen4, 2 of 40 layers with misses: the readback costs 15.1 us a layer (0.60 ms a step), the slot map dispatch 2.0 more
- qwen4, 2 of 40 layers with misses: batched: saves 1.9 (1.4 to 2.5) us a layer, gate 2: below the gate
- qwen4, 2 of 40 layers with misses: four: saves 4.9 (4.1 to 5.4) us a layer, gate 4: GO
- qwen4, 2 of 40 layers with misses: three: saves 6.9 (6.6 to 7.4) us a layer, gate 4: GO
- qwen4, 2 of 40 layers with misses: one: saves 7.8 (7.4 to 8.4) us a layer, gate 8: below the gate
- qwen4, 2 of 40 layers with misses: direct-wc: saves -3.6 (-8.7 to 4.2) us a layer, gate 8: NO
- qwen4, 2 of 40 layers with misses: direct-wc-stream: saves 13.4 (12.9 to 14.1) us a layer, gate 8: GO
- qwen4, 2 of 40 layers with misses: direct-wb: saves 11.7 (11.3 to 12) us a layer, gate 8: GO
Correctness: every check passed.
JSON: <repo>\.tune\readback.json

(exit 0)

===== GpuBench disk-upload --file <Qwen3-30B-A3B-Q4_K_M.gguf> --json .tune/disk-upload.json
# disk to VRAM spike: NVIDIA GeForce RTX 3060, driver 32.0.16.2147, Microsoft Windows NT 10.0.26300.0, 8 CPU threads
RAM 55810 MiB available of 65373; experts of 884736 + 884736 + 1290240 bytes
DirectStorage 1.4: loaded, telemetry off.

## E: WD_BLACK SN850X 2000GB, NVMe, NTFS, 949 GiB free
Scratch file: 2048 MiB written in 0.5 s (4.30 GB/s).
BypassIO: supported, flags 0x8.
Unbuffered reads straight into a mapped staging buffer work; about 5.29 GB/s, so 4096 MiB per figure.

### rates: 3 runs per arm
| arm | shape | GB/s, median (range) | CPU s per GiB | RAM taken, MiB | page faults | wrong words |
|---|---|---|---|---|---|---|
| bounce | experts | 6.74 (6.62-6.74) | 0.164 | 15 | 2643 | 0 |
| direct | experts | 6.91 (6.85-6.92) | 0.089 | 5 | 1093 | 0 |
| bounce | load | 6.65 (6.64-6.66) | 0.098 | 41 | 8210 | 0 |
| direct | load | 6.77 (6.76-6.77) | 0.049 | 0 | 63 | 0 |
| dstorage | experts | 6.73 (6.68-6.77) | 0.109 | 6 | 136 | 0 |
| dstorage | load | 6.88 (6.87-6.88) | 0.070 | 11 | 26 | 0 |
- DirectStorage takes at most 16 MiB of VRAM: yes, 10 MiB, CreateQueue1 (uncompressed only), staging 128 MiB
| cold | experts | 3.06 (2.84-3.06) | 1.008 | 487 | 129984 | 0 |
| cold-prefetch | experts | 4.24 (3.80-4.24) | 0.882 | 501 | 129953 | 0 |
| cold | load | 1.42 (1.41-1.47) | 0.500 | 460 | 122820 | 0 |
| cold-prefetch | load | 2.24 (2.23-2.26) | 0.300 | 479 | 122816 | 0 |
| warm | experts | 14.33 (14.23-14.39) | 0.158 | 1 | 154 | 0 |
| warm | load | 13.64 (13.43-13.67) | 0.083 | 0 | 2 | 0 |
| dstorage-mapped | experts | 6.79 (6.76-6.80) | 0.116 | 2 | 32 | 0 |
| dstorage-mapped | load | 6.87 (6.85-6.87) | 0.078 | 7 | 3 | 0 |
- direct reads leave the page cache alone (under 64 MiB): yes, 5 MiB of RAM gone after 24569 MiB read (other programs move this too)

### sweep: one run each
| arm | shape | GB/s, median (range) | CPU s per GiB | RAM taken, MiB | page faults | wrong words |
|---|---|---|---|---|---|---|
| direct | 1 MiB reads, 1 at once | 4.28 (4.28-4.28) | 0.059 | 0 | 0 | 0 |
| direct | 1 MiB reads, 2 at once | 6.77 (6.77-6.77) | 0.086 | 2 | 0 | 0 |
| direct | 1 MiB reads, 8 at once | 6.90 (6.90-6.90) | 0.098 | -91 | 1 | 0 |
| direct | 1 MiB reads, 16 at once | 6.93 (6.93-6.93) | 0.094 | 2 | 35 | 0 |
| direct | 1 MiB reads, 32 at once | 6.93 (6.93-6.93) | 0.094 | 3 | 0 | 0 |
| direct | 64 KiB reads, 4 at once | 4.87 (4.87-4.87) | 0.617 | 3 | 136 | 0 |
| direct | 1024 KiB reads, 4 at once | 6.93 (6.93-6.93) | 0.121 | 4 | 0 | 0 |
| direct | 3072 KiB reads, 4 at once | 6.93 (6.93-6.93) | 0.094 | 2 | 2 | 0 |
| direct | 32768 KiB reads, 4 at once | 6.83 (6.83-6.83) | 0.074 | 13 | 0 | 0 |
| dstorage | 64 KiB requests, staging 128 MiB | 5.82 (5.82-5.82) | 0.219 | 0 | 7 | 0 |
| dstorage | 1024 KiB requests, staging 128 MiB | 6.83 (6.83-6.83) | 0.121 | 3 | 0 | 0 |
| dstorage | 32768 KiB requests, staging 128 MiB | 6.84 (6.84-6.84) | 0.070 | 3 | 0 | 0 |

### requests: 4096 reads of 64 KiB
| arm | shape | GB/s, median (range) | CPU s per GiB | RAM taken, MiB | page faults | wrong words |
|---|---|---|---|---|---|---|
| direct | 64 KiB, 1 at once | 0.48 (0.48-0.48) | 0.812 | 3 | 42 | 0 |
| dstorage | 64 KiB, 1 at once | 0.48 (0.48-0.48) | 0.562 | 2 | 0 | 0 |
- cost of a request, 1 at once: direct 137 us and 50 us of CPU, DirectStorage 136 us and 34 us of CPU
- a DirectStorage request takes at most twice a direct one: yes, 0.99x
| direct | 64 KiB, 8 at once | 1.85 (1.85-1.85) | 2.000 | 0 | 5 | 0 |
| dstorage | 64 KiB, 8 at once | 0.42 (0.42-0.42) | 0.750 | 2 | 0 | 0 |
- cost of a request, 8 at once: direct 36 us and 122 us of CPU, DirectStorage 156 us and 46 us of CPU

### latency: one expert (3059712 bytes in three matrices) from the request to VRAM, 200 times
| arm | p50 ms | p99 ms |
|---|---|---|
| bounce | 0.83 | 1.04 |
| direct | 0.78 | 0.84 |
| dstorage | 1.16 | 1.81 |

### ram: experts into slots of system memory
| arm | shape | GB/s, median (range) | CPU s per GiB | RAM taken, MiB | page faults | wrong words |
|---|---|---|---|---|---|---|
| bounce | ram | 6.84 (6.77-6.85) | 0.165 | 7 | 1933 | 0 |
| direct | ram | 6.90 (6.89-6.91) | 0.052 | -1 | 0 | 0 |
| dstorage | ram | 6.85 (6.85-6.86) | 0.082 | 7 | 0 | 0 |
- ram: direct as fast as today's reader (97%) with less CPU: yes, 101%, CPU 31%

### order: 1000 rewrites of a slot right after its readers, rewrites beside readers, cancelled and failing reads
- direct: 1000 rewrites after the slot's readers: 0 words too early, 0 too late
- direct: 992 slots rewritten beside readers of other slots: 0 words of the others changed, 0 of the last ones wrong
- direct: 60 of 64 reads cancelled; past the end: EndOfStreamException; the reader works after both
- dstorage: 1000 rewrites after the slot's readers: 0 words too early, 0 too late
- dstorage: 992 slots rewritten beside readers of other slots: 0 words of the others changed, 0 of the last ones wrong
- dstorage: 64 reads cancelled (batch 0x800703E3); past the end: 0x89240007; larger than the staging buffer: 0x89240008; closed file: 0x8924000B; the queue works after each
- VRAM of CreateQueue (with decompression): 256 MiB

### verdict for E: (NVMe)
- experts: direct as fast as today's reader (97%): yes, 102%
- experts: direct takes at most 60% of its CPU time: yes, 54%
- experts: direct beats the cold page cache by 15% (build vram-read=auto): yes, 1.63x cold-prefetch
- experts: direct beats the warm page cache by 5% (default even when cached): NO, 0.48x
- experts: DirectStorage beats direct by 10%, or by 20% of CPU time at the same rate: NO, 0.98x, CPU 131% (dstorage-mapped)
- load: direct as fast as today's reader (97%): yes, 102%
- load: direct takes at most 60% of its CPU time: yes, 51%
- load: direct beats the cold page cache by 15% (build vram-read=auto): yes, 3.02x cold-prefetch
- load: direct beats the warm page cache by 5% (default even when cached): NO, 0.50x
- load: DirectStorage beats direct by 10%, or by 20% of CPU time at the same rate: NO, 1.02x, CPU 142% (dstorage)
Verdict: GO for direct reads on this class of drive: send this report.

Every check that ran passed.
JSON: <repo>\.tune\disk-upload.json

(exit 0)
```

</details>

### Notes

- **`dml-gemm-q4:dml` removes the device (887A0006).** `dllm calibrate --full` died on it three times in a row. It is marked blacklisted, but `--full` gives blacklisted candidates one more try, so `collect-env.ps1` could not finish on this machine. Workaround used: `dllm calibrate --selector <id>` for the selectors still untimed, then `collect-env.ps1 -NoCalibrate`. There is therefore no `calibrate.json`; the cached per-adapter kernel calibration is attached instead. The planner cost model line is in the plans.
- `dllm dev kernels` reports 11 failed candidates. The first is `dml-gemm-q4:dml`; the others say the device was removed earlier in the same process, so they look like collateral (they passed their check during calibration or a model load).
- GpuBench `predication` ended with `System.TimeoutException: GPU work (fence 1460) did not finish within 00:00:10`.
- **Planner estimate vs measurement** (more than 20% apart): estimates are for a half-full context; 8B 17.0 tok/s estimated, 22.9 measured at 4K (+35%); 30B-A3B 29.3 estimated, 39.3 measured at 4K (+34%).
- `expert-lru=layer` on 30B-A3B: decode +3.1%, `faster` at 5 runs (the 3-run screen was +3.0%, `noise`). No column in `AdapterDefaults.Rows`.
- `prefill-pass-experts=8` on 30B-A3B: chat prefill +3.6% `faster` at 3 runs but +2.9% `noise` at 5; ctx prefill to 1K +3.4% `faster`, no change at 4K and 8K. No column in `AdapterDefaults.Rows`.
- `dml-gemm` measured `dml` 3.50x over `own`, but `attn-prefill` stays on `own`, so the search did not exercise it.
- Not tried: the other `attn-tile-shape` candidates; on 30B-A3B, `gpu-compute-units` and `gpu-frame-spin-us`. No model with an MTP layer was measured.
- GpuBench `gpu-upload` and `existing-heap` were skipped (contributor's choice, heavy on VRAM and RAM). Absolute paths in the GpuBench output are replaced with `<repo>`.
- A custom power plan was active; its GUID is replaced with `custom` in the environment table.
