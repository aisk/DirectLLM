# DirectLLM

[English](README.md) | [简体中文](README.zh-CN.md) | 日本語

DirectLLM は、C# で書かれた Windows 向けのローカル LLM 推論エンジンです。GGUF モデルを読み込み、D3D12 に対応した任意の GPU、CPU、またはその両方に分割して実行します。GPU のメモリに収まらない大きなモデルも、メモリの少ないカードで動かせます。.NET ライブラリ、コマンドラインツール（`dllm`）、OpenAI 互換の HTTP サーバーの 3 つの形で提供しています。

## 対応範囲

| 項目 | 対応内容 |
|---|---|
| **モデル** | Qwen3 の密モデルと MoE（`qwen3`、`qwen3moe`）、Qwen3.5 の密モデルと MoE（`qwen35`、`qwen35moe`：Gated DeltaNet ハイブリッド）、Qwen4 MoE（`qwen4exp`：hyper-connections、QSA スパースアテンション、n-gram 埋め込み） |
| **画像入力** | Qwen3.5 と Qwen4（モデル用の mmproj GGUF が必要。Qwen3-VL 視覚エンコーダーを CPU で実行）：`dllm run --image`、対話中の `/image`、OpenAI・Responses・Anthropic 各 API の画像パーツ |
| **量子化形式** | CPU と GPU：F32、F16、BF16、Q8_0、Q4_0、Q4_1、Q5_0、Q5_1、Q2_K、Q3_K、Q4_K、Q5_K、Q6_K、IQ2_XXS、IQ2_XS、IQ2_S、IQ3_XXS、IQ3_S、IQ4_NL、IQ4_XS、MXFP4（BF16 と Q4_0 は転送時に変換） |
| **ハードウェア** | D3D12 対応の任意の GPU（開発環境は AMD RX 6800）、AVX2/FMA 対応の x64 CPU、Windows 10/11 |
| **インターフェース** | .NET ライブラリ、`dllm` CLI（run、serve、plan、inspect など）、SSE ストリーミングと思考過程（reasoning）の出力に対応した OpenAI 互換サーバー |

## なぜ DirectLLM か

- **Windows「にも」対応するのではなく、Windows を第一に考えています。** 一般向け GPU の多くは Windows PC に載っていますが、そこでローカル推論をしようとすると、WSL や CUDA/ROCm ツールキット、Vulkan への移植版に頼るのが普通です。DirectLLM は Windows を直接の対象にしているため、メモリ管理機構、I/O スタック（バッファリングなしの読み込みや重複 I/O、メモリマップトファイルの裏にあるページキャッシュ）、スレッドスケジューリングに合わせて最適化できます。配布も SDK のインストールが要らない単一の .NET アプリで済みます。
- **Direct3D 12 はほぼすべての GPU で動きます。** AMD、NVIDIA、Intel（Arc と内蔵 GPU）、Snapdragon X 搭載ノート PC の Qualcomm Adreno、そのほか WDDM ドライバを持つあらゆる GPU が対象です。Windows では、D3D12 こそがどのベンダーも提供・認定し、ゲーム向けに最適化している API です。CUDA や ROCm のツールキットが対応しないデバイスでも、ドライバが動作を保ち続けているのはこの API です。
- **Vulkan は使いません。** Windows の Vulkan ドライバは、ベンダーによって品質にばらつきがあり、特に演算用途や Intel・Qualcomm のハードウェアで顕著です。D3D12 を使えば、この種のドライバの不具合や機能の欠落をまとめて避けられます。
- **他のプラットフォームに相当するものがない Direct3D の機能**も活用できます。すでに使っているものもあれば、理論上は使えるというものもあります。
  - **DXGI のメモリ予算**：本エンジンはすでに OS が示す VRAM 予算をもとに配置を計画しています。`SetVideoMemoryReservation`、予算変更の通知、常駐優先度を使えば、OS から VRAM を確保したり、他のアプリケーションの起動・終了に応じてエキスパートキャッシュを伸縮させたりできるはずです。
  - **DirectStorage**：NVMe から GPU メモリへ直接読み込み、GPU 上で展開できます。モデルが RAM に収まらなくなったときの、エキスパートの逐次読み込みに向いています。
  - **統合メモリ**：内蔵 GPU（Intel、AMD APU、Snapdragon）は CPU とメモリを共有しています。CPU から見える D3D12 ヒープを使えば、コピーなしで実行できる可能性があります。
  - **新しいシェーダーモデル**：Wave 組み込み関数（導入済み）、MoE のルーティングを CPU との往復なしに GPU 上で完結させる SM 6.8 のワークグラフ、最近の GPU が備える行列演算ユニットを使うための SM 6.9 の cooperative vectors。
  - **NPU 向けの DirectML / Windows ML**：Copilot+ PC では、処理の一部を NPU に任せられる可能性があります。
  - **システムとの統合**：タスクマネージャーでプロセスごとの GPU 使用率を確認できます。ハードウェアアクセラレータによる GPU スケジューリングとプロセス優先度により、推論がデスクトップやゲームと GPU を行儀よく分け合えます。共有リソースや PIX によるプロファイリングも、ほかの D3D12 アプリと同じように使えます。

## 仕組み

- **GPU**：D3D12 上で動く自前の HLSL 演算カーネルを使い、4 ビット・8 ビットの重みを fp16 に複製せずそのまま読み込みます。DirectML は、ベンチマークで優位性が確認できた箇所（長いコンテキストの事前計算（prefill）におけるアテンション）に限って使っています。
- **CPU**：すべての量子化形式に対応した AVX2/FMA カーネルで、GPU に載せきれない部分を受け持ちます。
- **VRAM・RAM・ディスクの 3 階層**（ディスクは GGUF ファイルそのものをメモリマップして使います）。配置計画器（`dllm plan`）が、そのマシンで実測・較正した帯域幅をもとに、どの層を GPU に置くか、MoE のエキスパートをいくつ VRAM にキャッシュするかを決めます。
  - **MoE エキスパートのキャッシュミス**：デコード時は CPU が RAM 上のデータで計算し、事前計算時は GPU に転送します。
  - **ハイブリッドモデル（Qwen3.5、Qwen4）**：再帰状態のチェックポイントを保持しているため、会話を巻き戻して共通の先頭部分を再利用できます。
- **正しさの検証**：ロジットを llama.cpp と突き合わせて確認しています（`dllm dev parity` とテストスイート）。

詳細は [`docs/design.md`](docs/design.md) を、各設計判断の経緯は [`docs/history.md`](docs/history.md) を参照してください。

### ディスク

どのディスクでも動きますが、NVMe SSD を推奨します。
- **モデルが RAM に収まる場合**、ディスク速度が効くのは読み込み時と、まだキャッシュされていない重みに初めてアクセスするときだけです。
- **収まらない場合**は、デコード中に MoE エキスパートをディスクから読むため、ディスク速度がそのまま生成速度を決めます。

次の表は、17 GB のエキスパートを持つ Qwen3-30B-A3B を、それより小さい RAM 領域（`--debug expert-arena=SIZE`）に押し込んで動かした場合の数値です。
- SATA の列と「すべて RAM 上」の基準値（`--debug hog-vram=12G`、VRAM 4 GB 程度のカード相当）は実測値です。括弧内の割合は、この基準値からの低下率です。
- それ以外の列は、1 トークンあたりの読み込み量（8 GB で 65 MiB、4 GB で 268 MiB）と、あわせて測定した演算時間から求めた推定値です。

| エキスパート用 RAM | エキスパートがすべて RAM 上（ディスク読み込みなし） | HDD（推定） | SATA SSD、560 MB/s | NVMe PCIe 3、~3 GB/s（推定） | NVMe PCIe 4、~6 GB/s（推定） |
|---|---|---|---|---|---|
| 8 GB | 19 tok/s | ~1-1.5 tok/s (−93%) | 5.0 tok/s (−73%) | ~10 tok/s (−47%) | ~11 tok/s (−42%) |
| 4 GB | 19 tok/s | ~0.3 tok/s (−98%) | 1.6 tok/s (−92%) | ~4.5-5 tok/s (−75%) | ~6 tok/s (−68%) |

## 性能

RX 6800 16 GB、Ryzen 7 5700X、RAM 32 GB、SATA SSD の環境で、既定の配置計画（モデルが RAM に収まる構成）を使い、ページキャッシュが温まった状態で測定しました。単位はトークン/秒です。

| モデル | 事前計算 | デコード |
|---|---|---|
| Qwen3-8B Q4_K_M | ~520 | ~74 |
| Qwen3-30B-A3B Q4_K_M (18.6 GB) | ~210-240 | ~70 |
| Qwen3.5-35B-A3B Q4_K_M (22 GB) | ~120-150 | ~46 |
| Qwen4-35B-A3B Q4_K_M (37 GB) | ~220-360 | ~46 |
| Qwen3-30B-A3B、4 GB カードを模擬（`--debug hog-vram=12G`） | ~140 | ~20 |
| Qwen3-30B-A3B、CPU のみ | ~40 | ~13 |

ほかの構成での結果、詳しい測定条件、比較用の llama.cpp の数値は [`docs/design.md`](docs/design.md#performance-measured) にまとめてあります。

## クイックスタート

.NET 10 SDK と、このリポジトリと同じ階層にチェックアウトした [Vortice.Windows](https://github.com/amerkoleci/Vortice.Windows)（`..\Vortice.Windows`）が必要です。

```
dotnet build -c Release
set DLLM=src\DirectLLM.Cli\bin\Release\net10.0\dllm.exe

%DLLM% recommend                                            # which catalog models suit this PC, with estimated speed
%DLLM% pull qwen3-30b-a3b-q4_k_m                            # download one (resumable, SHA-256 checked)
%DLLM% run  -m qwen3-30b-a3b-q4_k_m                         # run it by catalog id, repository or file path
%DLLM% pull unsloth/Qwen3.5-9B-GGUF:Q8_0                    # any supported GGUF repository on Hugging Face
%DLLM% plan -m Qwen4-35B-A3B-Q4_K_M.gguf                    # where each part will live, and the estimated speed
%DLLM% run  -m Qwen4-35B-A3B-Q4_K_M.gguf                    # interactive chat (/help lists its commands)
%DLLM% run  -m Qwen3-8B-Q4_K_M.gguf -p "Hello" --reasoning-effort off   # one prompt
%DLLM% serve -m Qwen3-30B-A3B-Q4_K_M.gguf --port 8080       # OpenAI-compatible server
```

`dllm recommend` はこの PC に合うモデルを 2 つ挙げます。5 tok/s 以上で動くなかで最も賢いものと、25 tok/s 以上で生成中にディスクを読まない快適なものです。`dllm pull` はモデルを `%USERPROFILE%\DirectLLM\models` に保存します（別の場所は `--dir`）。Ctrl+C で一時停止し、同じコマンドをもう一度実行すれば続きから再開します。保存したモデルは `-m` にカタログ ID やリポジトリ名を書くだけで使えます。分割 GGUF（`-00001-of-00003.gguf`）はどの分割ファイルを指定しても読み込めます。

サーバーは OpenAI の公式クライアントからそのまま使えます。
```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
print(client.chat.completions.create(model="x", messages=[{"role": "user", "content": "hi"}]).choices[0].message.content)
```

.NET からは次のように使います。
```csharp
using var engine = Engine.Load(@"Qwen3-8B-Q4_K_M.gguf", new EngineOptions { ContextSize = 4096 });
using var session = engine.CreateSession();
await foreach (var piece in session.ChatAsync(messages, SamplingOptions.Qwen3NoThinking, new ChatOptions { ReasoningEffort = ReasoningEffort.Off }))
    Console.Write(piece.Text);
```

## ドキュメント

- [`docs/reference.md`](docs/reference.md)：ビルドとテストの方法、CLI の全コマンドとオプション、環境変数、HTTP エンドポイント、ライブラリ API、ソースコードの構成。
- [`docs/design.md`](docs/design.md)：アーキテクチャ、配置計画器、GPU カーネル、MoE キャッシュ、性能の実測値、既知の制限。
- [`docs/README.md`](docs/README.md)：全ドキュメントの索引。Qwen3.5 と Qwen4 の調査メモやレビューもここから辿れます。

## 性能データの提供

本エンジンの調整はまだ 1 台の PC（RX 6800）でしか行っていないため、他の機種での計測値が何よりも役に立ちます。特に NVIDIA RTX、Intel Arc、Radeon RX 7000/9000、内蔵 GPU、Snapdragon の GPU での値を求めています。リポジトリには、この作業を引き受ける [Claude Code](https://www.anthropic.com/claude-code) のスキルが含まれています。チェックアウトしたリポジトリを Claude Code で開き、`/tune-for-my-hardware` を実行してください。お使いの機器の構成を記録し、決まった手順で性能を計測し、設定の範囲での調整（デバッグキーと GPU の機種ごとの既定値。カーネルや設計には手を加えません）を試したうえで、あなたのフォークからプルリクエストを作成します。計測ではっきり速くなる設定があればその機種向けの既定値を、なければ `docs/hardware/` 以下に置く報告書を提出します。ダウンロードや長時間の処理の前には必ず確認を求めます。所要時間は 1～3 時間ほどです。従う規則は [`.claude/skills/tune-for-my-hardware`](.claude/skills/tune-for-my-hardware/SKILL.md) にまとめてあります。

## 現状と制限

- 現時点で対応しているのは Qwen 系のアーキテクチャだけです。
- 1 つのエンジンで同時に扱えるセッションは 1 つです。
- Q4_0、Q4_1、Q5_0、Q5_1、BF16 の GPU カーネルはまだありません。これらの形式の層は CPU で実行します。
- Qwen4 の MTP ヘッド（投機的デコーディング）はまだ使っていません。
