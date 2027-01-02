# DirectLLM

[![CI](https://github.com/aisk/DirectLLM/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/aisk/DirectLLM/actions/workflows/ci.yml) [![NuGet: dllm](https://img.shields.io/nuget/v/dllm?label=dllm)](https://www.nuget.org/packages/dllm) [![NuGet: DirectLLM](https://img.shields.io/nuget/v/DirectLLM?label=DirectLLM)](https://www.nuget.org/packages/DirectLLM)

[English](README.md) | [简体中文](README.zh-CN.md) | 日本語

DirectLLM は、C# で書かれた Windows 向けのローカル LLM 推論エンジンです。GGUF モデルを読み込み、D3D12 に対応した任意の GPU、CPU、またはその両方に分割して実行します。GPU のメモリに収まらない大きなモデルも、メモリの少ないカードで動かせます。.NET ライブラリ、コマンドラインツール（`dllm`）、OpenAI と Anthropic の API に互換の HTTP サーバー、そして通知領域に常駐したままサーバーを続けられる Windows アプリの 4 つの形で提供しています。

<a href="https://apps.microsoft.com/detail/9NBG99WDNF59">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://get.microsoft.com/images/ja%20light.svg">
    <img src="https://get.microsoft.com/images/ja%20dark.svg" width="200" alt="Microsoft Store から入手">
  </picture>
</a>

![DirectLLM アプリ：コード エージェントが接続するローカル サーバー](docs/images/app-server.png)

## 対応範囲

| 項目 | 対応内容 |
|---|---|
| **モデル** | Qwen3 の密モデルと MoE（`qwen3`、`qwen3moe`）、Qwen3.5 の密モデルと MoE（`qwen35`、`qwen35moe`：Gated DeltaNet ハイブリッド）、Qwen4 MoE（`qwen4exp`：hyper-connections、QSA スパースアテンション、n-gram 埋め込み）、密モデルの Qwen2.5（`qwen2`）、Llama 3（`llama`）、Granite 4.2（`granite`）、Muse Glimmer 30B（`muse-glimmer`：スライディングウィンドウ注意、テキストのみ） |
| **量子化形式** | CPU と GPU：F32、F16、BF16、Q8_0、Q4_0、Q4_1、Q5_0、Q5_1、K 系（Q2_K～Q6_K）、IQ 系（IQ2_XXS、IQ2_XS、IQ2_S、IQ3_XXS、IQ3_S、IQ4_NL、IQ4_XS）、MXFP4 |
| **LoRA アダプター** | llama.cpp 形式の GGUF LoRA アダプターを実行時に適用（GPU・CPU 両対応。密な行列、MoE のエキスパート、埋め込みのいずれにも対応し、複数の同時適用も可能）：`--lora FILE`、`--lora-scaled FILE:SCALE`、またはデスクトップアプリの設定 |
| **画像入力** | Qwen3.5 と Qwen4（モデル用の mmproj GGUF が必要。Qwen3-VL 視覚エンコーダーを GPU または CPU で実行）：`dllm run --image`、対話中の `/image`、デスクトップアプリ、サーバーの全 API の画像パーツ |
| **投機的デコード** | モデル自身の MTP 層が続くトークンを下書きし、1 回の計算でまとめて検証します（Qwen4 と、MTP 層を残した Qwen3.5 の GGUF）。既定では Qwen4 は GPU でも CPU でも、Qwen3.5 は GPU 上で有効になり、通常のデコードより速いと実測できる間だけ働きます |
| **長いコンテキスト** | `--context auto` は、GPU に載る層を減らさず、コンテキストが満杯でも 4K 時の 75% 以上のデコード速度（または 1 トークンあたり 7.5 ms 以内の遅れ）を保ち、短いターン（プリフィルとデコード）も 4K 時の 75% 以上の速さを保てる範囲で、モデルの学習時の長さ（上限 128K）までコンテキストを広げます。16 GB のカードではQwen3-8B と Qwen3-30B-A3B で 16K、Qwen3.5-35B-A3B で 64K、Qwen4-35B-A3B で 128K です。`dllm serve` の既定である `auto:agents` は、コンテキスト全体をゼロから読む時間が推定 10 分以内に収まる範囲で、最大 256K まで広げます。KV キャッシュは会話が伸びるにつれてエキスパートキャッシュから VRAM を取り戻しながら増えるので、短い会話は 4K のときの速度のままです。`max` ならモデルの学習時の長さまで使えます |
| **メモリ** | Windows が割り当てる VRAM 予算に合わせて配置を計画します。実行中に他のプログラムが VRAM や RAM を必要とすれば、VRAM と RAM 上の MoE エキスパートキャッシュを縮め、解放されれば元に戻します |
| **モデルの入手** | `dllm recommend` は内蔵カタログの Qwen・Llama・Granite・Muse Glimmer の GGUF をこの PC 向けに計画し、2 つを推薦します。`dllm pull` はそれらや、Hugging Face 上の対応する任意の GGUF リポジトリを取得します |
| **サーバー** | `/v1/chat/completions`、`/v1/completions`、`/v1/responses`、Anthropic 形式の `/v1/messages`：SSE ストリーミング、思考過程（reasoning）、ツール呼び出し、JSON スキーマに従う構造化出力、要求時のモデル読み込み |
| **Windows アプリ** | Markdown と画像に対応した対話、推薦付きのモデル取得、内蔵サーバー、ウィンドウを閉じても通知領域に常駐してサーバーを続ける機能 |
| **ハードウェア** | D3D12 対応の任意の GPU（開発環境は AMD RX 6800）、AVX2/FMA 対応の x64 CPU、Windows 10/11 |

## なぜ DirectLLM か

- **Windows「にも」対応するのではなく、Windows を第一に考えています。** 一般向け GPU の多くは Windows PC に載っていますが、そこでローカル推論をしようとすると、WSL や CUDA/ROCm ツールキット、Vulkan への移植版に頼るのが普通です。DirectLLM は Windows を直接の対象にしているため、メモリ管理機構、I/O スタック（バッファリングなしの読み込みや重複 I/O、メモリマップトファイルの裏にあるページキャッシュ）、スレッドスケジューリングに合わせて最適化できます。配布も SDK のインストールが要らない単一の .NET アプリで済みます。
- **Direct3D 12 はほぼすべての GPU で動きます。** AMD、NVIDIA、Intel（Arc と内蔵 GPU）、Snapdragon X 搭載ノート PC の Qualcomm Adreno、そのほか WDDM ドライバを持つあらゆる GPU が対象です。Windows では、D3D12 こそがどのベンダーも提供・認定し、ゲーム向けに最適化している API です。CUDA や ROCm のツールキットが対応しないデバイスでも、ドライバが動作を保ち続けているのはこの API です。
- **Vulkan は使いません。** Windows の Vulkan ドライバは、ベンダーによって品質にばらつきがあり、特に演算用途や Intel・Qualcomm のハードウェアで顕著です。D3D12 を使えば、この種のドライバの不具合や機能の欠落をまとめて避けられます。
- **他のプラットフォームに相当するものがない Direct3D の機能**も活用できます。すでに使っているものもあれば、理論上は使えるというものもあります。
  - **DXGI のメモリ予算**：本エンジンは OS が示す VRAM 予算をもとに配置を計画し、予算変更の通知を受けて動き、エキスパートキャッシュの常駐優先度を他のバッファより低くしています。そのため、他のアプリケーションが VRAM を使えばキャッシュを縮め、終了すれば元に戻します。`SetVideoMemoryReservation` を使えば、OS から VRAM を確保することもできるはずです。
  - **DirectStorage**：NVMe から GPU メモリへ直接読み込み、GPU 上で展開できます。モデルが RAM に収まらなくなったときの、エキスパートの逐次読み込みに向いています。
  - **統合メモリ**：内蔵 GPU（Intel、AMD APU、Snapdragon）は CPU とメモリを共有しています。CPU から見える D3D12 ヒープを使えば、コピーなしで実行できる可能性があります。
  - **新しいシェーダーモデル**：Wave 組み込み関数（導入済み）、MoE のルーティングを CPU との往復なしに GPU 上で完結させる SM 6.8 のワークグラフ、最近の GPU が備える行列演算ユニットを使うための Shader Model 6.10 の LinAlg 行列演算（2026 年 4 月からプレビュー）。
  - **NPU 向けの DirectML / Windows ML**：Copilot+ PC では、処理の一部を NPU に任せられる可能性があります。
  - **システムとの統合**：タスクマネージャーでプロセスごとの GPU 使用率を確認できます。ハードウェアアクセラレータによる GPU スケジューリングとプロセス優先度により、推論がデスクトップやゲームと GPU を行儀よく分け合えます。共有リソースや PIX によるプロファイリングも、ほかの D3D12 アプリと同じように使えます。

## 仕組み

- **GPU**：D3D12 上で動く自前の HLSL 演算カーネルを使い、4 ビット・8 ビットの重みを fp16 に複製せずそのまま読み込みます。プロンプト処理（prefill）では、活性値を llama.cpp の CPU 経路と同じ方式で int8 に量子化し、パック化された int8 内積で行列積を計算できます（シェーダーモデル 6.4 が必要）。キャリブレーションが GPU 上でこうしたカーネルの選択肢ごとに結果を検証し、最初の数回のロードで通常のカーネルと速度を比べて、速い方を採用します。DirectML は、計測で速いと確認できた箇所に限って使っています。DirectML の行列積はこのキャリブレーションの候補の一つで、長いコンテキストの prefill におけるアテンションは、自前のアテンションカーネルがどれも扱わないヘッド構成の場合に限られます。
- **CPU**：すべての量子化形式に対応した AVX2/FMA カーネルで、GPU に載せきれない部分を受け持ちます。
- **VRAM・RAM・ディスクの 3 階層**（ディスクは GGUF ファイルそのものをメモリマップして使います）。配置計画器（`dllm plan`）が、そのマシンで実測・較正した帯域幅をもとに、どの層を GPU に置くか、MoE のエキスパートをいくつ VRAM にキャッシュするかを決めます。
  - **MoE エキスパートのキャッシュミス**：デコード時は CPU が RAM 上のデータで計算し、事前計算時は GPU に転送します。
  - **ハイブリッドモデル（Qwen3.5、Qwen4）**：再帰状態のチェックポイントを保持しているため、会話を巻き戻して共通の先頭部分を再利用できます。
- **投機的デコード**：MTP 層が GPU または CPU 上で続くトークンを下書きし、本体のモデルが 1 回のバッチでまとめて検証します。下書きが棄却されても、KV キャッシュと再帰状態を再計算なしで正確に巻き戻します。
- **正しさの検証**：ロジットを llama.cpp と突き合わせて確認しています（`dllm dev parity` とテストスイート）。

詳細は [`docs/design.md`](docs/design.md) を、主な設計判断の根拠となった計測は [`docs/decisions.md`](docs/decisions.md) を参照してください。

### 階層ごとの速度

重みが下の階層に落ちるほど遅くなります。以下は Qwen3-30B-A3B Q4_K_M（18.6 GB、うち 17 GB が MoE エキスパート）の開発機でのデコード速度で、重みが 16 GB のカードから下の階層へ溢れていく様子を示しています。

| エキスパートの置き場所 | デコード（tok/s） | |
|---|---|---|
| VRAM：16 GB のカードに 12 GB 分をキャッシュ | ~86 | ███████████████ |
| VRAM と RAM：8 GB のカードで小さめのキャッシュ、キャッシュに無い分は CPU で計算 | ~51 | █████████ |
| RAM：すべて CPU で計算（`--debug experts=cpu`。4 GB のカードでは小さなキャッシュを持ち ~29） | ~23 | ████ |
| ディスク、NVMe SSD（エキスパート用 RAM 8 GB、推定） | ~10 | ██ |
| ディスク、SATA SSD（エキスパート用 RAM 8 GB） | ~6 | █ |
| ディスク、HDD（推定） | ~1 | ▏ |

測定方法は下の性能表と同じです（486 トークンのプロンプトの後。短いプロンプトの後では最初の行は約 77）。小さいカードと少ない RAM は模擬しています（`--debug hog-vram=N`、`--debug expert-arena=SIZE`）。推定値は 1 トークンあたりの読み込み量（65 MiB）と、あわせて測った演算時間から求めました。モデルが RAM に収まる間、ディスクが効くのは読み込み時だけです。デコード中にエキスパートをディスクから読むようになると速度はディスクで決まるため、NVMe SSD を推奨します。測定値の一覧は [`docs/design.md`](docs/design.md#performance-measured) にあります。

## 性能

RX 6800 16 GB、Ryzen 7 5700X、RAM 32 GB、SATA SSD の環境で、既定の配置計画と既定の投機的デコード（`auto`）を使って測定しました。各値は慣らし運転 1 回の後の 3 回の中央値で、486 トークンの英語プロンプトを入力し、思考なし・貪欲サンプリングで 256 トークンを生成しています。単位はトークン/秒です。

| モデル | 事前計算 | デコード |
|---|---|---|
| Qwen3-0.6B Q8_0 | ~4700 | ~294 |
| Qwen3-8B Q4_K_M | ~1060 | ~78 |
| Qwen3-30B-A3B Q4_K_M (18.6 GB) | ~310 | ~86 |
| Qwen3.5-0.8B Q8_0 | ~4200 | ~324（投機なしで ~306） |
| Qwen3.5-9B Q4_K_M | ~980 | ~70 |
| Qwen3.5-35B-A3B Q4_K_M (22 GB) | ~252 | ~69 |
| Qwen4-35B-A3B Q4_K_M (37 GB) | ~256 | ~66（投機なしで ~57） |
| Qwen2.5-0.5B Instruct Q8_0 | ~5700 | ~400 |
| Llama 3.2 1B Instruct Q8_0 | ~4000 | ~256 |
| Granite 4.2 3B Q4_K_M | ~1740 | ~123 |
| Muse Glimmer 1.5 30B Q4_K (15.7 GB) | ~350 | ~18（`-c 4096` で ~22） |
| Qwen3-30B-A3B、4 GB カードを模擬（`--debug hog-vram=12G`） | ~173 | ~29 |
| Qwen3-30B-A3B、CPU のみ | ~41 | ~14 |

2026-12-22 の測定です（Qwen2.5、Llama、Granite は 2026-12-12、Muse Glimmer は 2026-12-30）。投機的デコードが効くのは MTP 層を残した GGUF だけです（ここでは Qwen3.5-0.8B と Qwen4）。測定に使った Qwen3.5-9B のファイルには MTP 層がありません。

このプロンプトは空のエキスパートキャッシュから始まる 1 バッチなので、上の MoE モデルの事前計算はエキスパートを GPU へ転送する速度で決まります。長いプロンプトはずっと速く、コンテキスト 8K から 64K まで Qwen4-35B-A3B は約 1400 トークン/秒、Qwen3.5-35B-A3B は 8K で約 1500、注意の計算が増える 64K では約 500 です（`dllm dev ctxbench`）。

ほかの構成での結果、詳しい測定条件、比較用の llama.cpp の数値は [`docs/design.md`](docs/design.md#performance-measured) にまとめてあります。

## クイックスタート

コマンドラインツールは NuGet からインストールできます（Windows 10/11 x64、.NET 10 ランタイムが必要）。

```
dotnet tool install -g dllm

dllm recommend                                            # which catalog models suit this PC, with estimated speed
dllm pull qwen3-30b-a3b-q4_k_m                            # download one (resumable, SHA-256 checked)
dllm run  -m qwen3-30b-a3b-q4_k_m                         # run it by catalog id, repository or file path
dllm pull unsloth/Qwen3.5-9B-GGUF:Q8_0                    # any supported GGUF repository on Hugging Face
dllm plan -m Qwen4-35B-A3B-Q4_K_M.gguf                    # where each part will live, and the estimated speed
dllm run  -m Qwen4-35B-A3B-Q4_K_M.gguf                    # interactive chat (/help lists its commands)
dllm run  -m Qwen3-8B-Q4_K_M.gguf -p "Hello" --reasoning-effort off   # one prompt
dllm serve -m Qwen3-30B-A3B-Q4_K_M.gguf --port 3556       # OpenAI and Anthropic API server
```

`dllm recommend` はこの PC に合うモデルを 2 つ挙げます。5 tok/s 以上で動くなかで最も賢いものと、25 tok/s 以上で生成中にディスクを読まない快適なものです。`dllm pull` はモデルを `%USERPROFILE%\DirectLLM\models` に保存します（別の場所は `--models-dir`）。Ctrl+C で一時停止し、同じコマンドをもう一度実行すれば続きから再開します。保存したモデルは `-m` にカタログ ID やリポジトリ名を書くだけで使えます。分割 GGUF（`-00001-of-00003.gguf`）はどの分割ファイルを指定しても読み込めます。

サーバーは OpenAI の公式クライアントからそのまま使えます。
```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:3556/v1", api_key="none")
print(client.chat.completions.create(model="x", messages=[{"role": "user", "content": "hi"}]).choices[0].message.content)
```

.NET からは [`DirectLLM`](https://www.nuget.org/packages/DirectLLM) パッケージ（`dotnet add package DirectLLM`）を使います。
```csharp
using DirectLLM.Runtime;
using DirectLLM.Tokenizer;

using var engine = Engine.Load(@"Qwen3-8B-Q4_K_M.gguf", new EngineOptions { Context = 8192 });
using var session = engine.CreateSession();
ChatMessage[] messages = [ChatMessage.User("Hello")];
await foreach (var piece in session.GenerateAsync(session.BuildChatPrompt(messages, ReasoningEffort.Off), engine.DefaultSampling(thinking: false),
                   new GenerationOptions { RenderSpecial = false }))
    Console.Write(piece.Text);
```

`EngineOptions` には `ILogger`（`Logger`。指定しなければログは出ません）、ディスク上のプレフィックスキャッシュのフォルダー（`PrefixCacheDirectory`。指定しなければディスクキャッシュは使いません）、シェーダー、キャリブレーション、ホットエキスパートのキャッシュのフォルダー（`CacheDirectory`。指定すると、MoE モデルは読み込み後のアイドル中に前回 VRAM キャッシュにあったエキスパートをアップロードします。`PreloadHotExperts`）も渡せます。

ソースからビルドするには .NET 10 SDK が必要です。`dotnet build -c Release` で `dllm.exe` が `src\DirectLLM.Cli\bin\Release\net10.0` にできます。Windows アプリは他のプロジェクトと一緒にビルドされ、`dotnet run --project src/DirectLLM.App -c Release` で起動します。モデルがまだなければ、この PC に合う推薦モデルを示し、取得まで行います。

## ドキュメント

- [`docs/app.md`](docs/app.md)：デスクトップアプリの利用手引き。初回起動、モデルの入手、対話、設定、サーバーとタスクトレイ、ログ、問題解決。
- [`docs/reference.md`](docs/reference.md)：ビルドとテストの方法、CLI の全コマンドとオプション、環境変数、HTTP エンドポイント、デスクトップアプリ、ライブラリ API、ソースコードの構成。
- [`docs/design.md`](docs/design.md)：アーキテクチャ、配置計画器、GPU カーネル、MoE キャッシュ、性能の実測値、既知の制限。
- [`docs/README.md`](docs/README.md)：全ドキュメントの索引。貢献者向けの手引き、設計判断の記録、今後の予定もここから辿れます。

## 性能データの提供

本エンジンの調整はまだ 1 台の PC（RX 6800）でしか行っていないため、他の機種での計測値が何よりも役に立ちます。特に NVIDIA RTX、Intel Arc、Radeon RX 7000/9000、内蔵 GPU、Snapdragon の GPU での値を求めています。リポジトリには、この作業を引き受ける [Agent Skill](https://agentskills.io) が含まれています。チェックアウトしたリポジトリをお使いのコーディングエージェントで開き、`tune-for-my-hardware` スキルの実行を依頼してください（Claude Code、Cursor、GitHub Copilot では `/tune-for-my-hardware`、Codex では `$tune-for-my-hardware` と入力します）。Gemini CLI、Antigravity、OpenCode も同じフォルダーを読み込みますが、現時点で全工程の動作を確認済みなのは Claude Code だけです。お使いの機器の構成を記録し、決まった手順で性能を計測し、設定の範囲での調整（デバッグキーと GPU の機種ごとの既定値。カーネルや設計には手を加えません）を試したうえで、あなたのフォークからプルリクエストを作成します。計測ではっきり速くなる設定があればその機種向けの既定値を、なければ `docs/hardware/` 以下に置く報告書を提出します。ダウンロードや長時間の処理の前には必ず確認を求めます。所要時間は 1～3 時間ほどです。従う規則は [`.agents/skills/tune-for-my-hardware`](.agents/skills/tune-for-my-hardware/SKILL.md) にまとめてあります。

## 現状と制限

- 対応しているのは上に挙げたアーキテクチャだけです。Qwen2.5、Llama 3、Granite 4.2 は密モデルのみです。
- Muse Glimmer はテキストのみです（画像と DFlash のドラフトモデルには対応していません）。16 GB のカードでは、Q4_K ファイルは 4K コンテキストで 52 層のうち 1 層が CPU に残ります。約 7000 トークンを超える会話で 4096 トークンより前に戻ると（以前のメッセージの編集など）、プロンプト全体を読み直します。
- IQ1_S、IQ1_M、TQ1_0、TQ2_0、NVFP4 には対応していません。これらの形式を含むファイルは読み込めません。
- 1 つのエンジンで複数のセッションを扱えますが、順伝播は一度に 1 つずつ実行します。サーバーも要求を 1 件ずつ処理します。
- 画像入力は Qwen3.5 と Qwen4 のみで、動画と音声には対応していません。
- 調整は 1 枚の GPU（RX 6800）でしか行っていません。協力の方法は前節をご覧ください。

## ライセンス

BSD 3-Clause です（[`LICENSE`](LICENSE)）。同梱しているサードパーティ製コンポーネントとそのライセンスは [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md) にあります。
