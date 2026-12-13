# Third-party notices

DirectLLM is licensed under the BSD 3-Clause License (`LICENSE`). It ships, or is built from, the third-party
components below, each under its own license. This file is copied next to the programs (the app and `dllm`, both of
which contain the server) and into the MSIX package, and the app's Settings page links to it. The full license and
notice files of the Microsoft binaries are copied next to it, in the `licenses` folder.

The list covers what the builds of `src/DirectLLM.App`, `src/DirectLLM.Cli` and `src/DirectLLM.Server` put in their
output (`dotnet list package --include-transitive` and the files in the output folders, December 2026). Build-only
packages that put nothing in the output (`Microsoft.Windows.SDK.BuildTools`, `Microsoft.Windows.SDK.BuildTools.MSIX`)
are not listed.

## Components

| Component | Version | Shipped in | License |
|---|---|---|---|
| [Markdig](https://github.com/xoofx/markdig) | 1.6.0 | app | BSD-2-Clause, [text below](#bsd-2-clause-markdig) |
| [H.NotifyIcon](https://github.com/HavenDV/H.NotifyIcon), H.GeneratedIcons.System.Drawing | 2.4.1 | app | MIT, [text below](#mit-license) |
| [CommunityToolkit.Mvvm](https://github.com/CommunityToolkit/dotnet) | 8.4.2 | app | MIT, [text below](#mit-license) |
| [Vortice.Windows](https://github.com/amerkoleci/Vortice.Windows) (Vortice.Direct3D12, .DXGI, .DirectX, .Dxc, .DirectML), packed from upstream `0d16289` into `packages/` | 3.8.4-dllm.0d16289 | app, dllm, server | MIT, [text below](#mit-license) |
| [Vortice.Mathematics](https://github.com/amerkoleci/Vortice.Mathematics) | 2.1.0 | app, dllm, server | MIT, [text below](#mit-license) |
| [SharpGen.Runtime, SharpGen.Runtime.COM](https://github.com/SharpGenTools/SharpGenTools) | 2.4.2-beta | app, dllm, server | MIT, [text below](#mit-license) |
| [System.CommandLine](https://github.com/dotnet/command-line-api) | 3.0.0 | dllm | MIT, [text below](#mit-license) |
| System.Numerics.Tensors, System.IO.Hashing, System.Security.Cryptography.ProtectedData, System.Drawing.Common, Microsoft.Win32.SystemEvents ([.NET](https://github.com/dotnet/runtime), [Windows Forms](https://github.com/dotnet/winforms)) | 9.0.0, 9.0.0, 11.0.1, 10.0.0, 10.0.0 | app, dllm, server | MIT, [text below](#mit-license) |
| [.NET runtime](https://github.com/dotnet/runtime) and [ASP.NET Core](https://github.com/dotnet/aspnetcore) shared frameworks, when the build is self-contained (the MSIX) | 10 | app | MIT, [text below](#mit-license); their own third-party notices: [runtime](https://github.com/dotnet/runtime/blob/main/THIRD-PARTY-NOTICES.TXT), [ASP.NET Core](https://github.com/dotnet/aspnetcore/blob/main/THIRD-PARTY-NOTICES.txt) |
| [Windows App SDK](https://github.com/microsoft/WindowsAppSDK) (Microsoft.WindowsAppSDK.WinUI, .Foundation, .Runtime, .DWrite, .Base, .InteractiveExperiences), app-local | 2.7.2 | app | Microsoft Software License Terms, Microsoft Windows App SDK: the `license.txt` of each package ([nuget.org](https://www.nuget.org/packages/Microsoft.WindowsAppSDK.Runtime/2.7.2/License)); [notice below](#windows-app-sdk-and-webview2) |
| [Microsoft Edge WebView2 SDK](https://aka.ms/webview) (`WebView2Loader.dll`, `Microsoft.Web.WebView2.Core.dll`), a dependency of WinUI | 1.0.3719.77 | app | BSD-3-Clause style, [text below](#microsoft-edge-webview2-sdk) |
| [DirectML](https://github.com/microsoft/DirectML) (`DirectML.dll` from the Microsoft.AI.DirectML package) | 1.15.2 | app, dllm, server | Microsoft Software License Terms, Microsoft DirectX Machine Learning (DirectML) ([nuget.org](https://www.nuget.org/packages/Microsoft.AI.DirectML/1.15.2/License)); its third-party notices: `licenses/DirectML-NOTICE.txt` |
| [DirectX Shader Compiler](https://github.com/microsoft/DirectXShaderCompiler) (`dxcompiler.dll`), via Vortice.Dxc.Native 1.0.5 | 1.9.2602 | app, dllm, server | University of Illinois/NCSA Open Source License, [text below](#directx-shader-compiler-dxcompilerdll); [DXC's third-party notices](https://github.com/microsoft/DirectXShaderCompiler/blob/main/ThirdPartyNotices.txt) |
| DXIL signing library (`dxil.dll`), via Vortice.Dxc.Native 1.0.5 | 1.9.2602 | app, dllm, server | Microsoft Software License Terms, Microsoft DirectX Shader Compiler (`LICENSE-MS.txt` in the [Vortice.Dxc.Native package](https://www.nuget.org/packages/Vortice.Dxc.Native/1.0.5) and the [DXC releases](https://github.com/microsoft/DirectXShaderCompiler/releases)) |
| [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp): the IQ codebooks (`Quant/IqTables.cs`, `Gpu/Shaders/iq_tables.hlsl`, from `ggml/src/ggml-common.h`) and the Unicode tables (`Tokenizer/UnicodeFlags.Data.cs`, from `src/unicode-data.cpp`), compiled into DirectLLM | - | app, dllm, server | MIT, [text below](#mit-license) |

The Microsoft-licensed binaries (Windows App SDK, DirectML, `dxil.dll`) are redistributed under the terms of their
licenses; those terms apply to them, not the BSD license of DirectLLM. You may not reverse engineer them except as
their licenses allow, and you may not remove their notices.

## MIT License

Copyright notices of the MIT-licensed components:

- H.NotifyIcon, H.GeneratedIcons.System.Drawing: Copyright (c) 2020 havendv
- CommunityToolkit.Mvvm: Copyright (c) .NET Foundation and Contributors
- Vortice.Windows: Copyright (c) Amer Koleci and Contributors
- Vortice.Mathematics: Copyright (c) Amer Koleci and contributors
- SharpGen.Runtime, SharpGen.Runtime.COM: Copyright (c) 2010-2017 Alexandre Mutel, 2017 Jeremy Koritzinsky
- System.CommandLine: Copyright (c) .NET Foundation and Contributors
- System.Numerics.Tensors, System.IO.Hashing, System.Security.Cryptography.ProtectedData, System.Drawing.Common,
  Microsoft.Win32.SystemEvents, the .NET runtime, ASP.NET Core: Copyright (c) .NET Foundation and Contributors
- llama.cpp / ggml: Copyright (c) 2023-2026 The ggml authors

Each is licensed under these terms:

```
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## BSD-2-Clause (Markdig)

```
Copyright (c) 2016-2026, Alexandre Mutel
All rights reserved.

Redistribution and use in source and binary forms, with or without modification
, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Microsoft Edge WebView2 SDK

```
Copyright (C) Microsoft Corporation. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

   * Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.
   * Redistributions in binary form must reproduce the above
copyright notice, this list of conditions and the following disclaimer
in the documentation and/or other materials provided with the
distribution.
   * The name of Microsoft Corporation, or the names of its contributors
may not be used to endorse or promote products derived from this
software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## DirectX Shader Compiler (dxcompiler.dll)

```
==============================================================================
LLVM Release License
==============================================================================
University of Illinois/NCSA
Open Source License

Copyright (c) 2003-2015 University of Illinois at Urbana-Champaign.
All rights reserved.

Developed by:

    LLVM Team

    University of Illinois at Urbana-Champaign

    http://llvm.org

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal with
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

    * Redistributions of source code must retain the above copyright notice,
      this list of conditions and the following disclaimers.

    * Redistributions in binary form must reproduce the above copyright notice,
      this list of conditions and the following disclaimers in the
      documentation and/or other materials provided with the distribution.

    * Neither the names of the LLVM Team, University of Illinois at
      Urbana-Champaign, nor the names of its contributors may be used to
      endorse or promote products derived from this Software without specific
      prior written permission.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH THE
SOFTWARE.
```

## Windows App SDK and WebView2

The Windows App SDK and WebView2 packages carry this notice (`NOTICE.txt`):

```
NOTICES AND INFORMATION
Do Not Translate or Localize

This software incorporates material from third parties.
Microsoft makes certain open source code available at https://3rdpartysource.microsoft.com,
or you may send a check or money order for US $5.00, including the product name,
the open source component name, platform, and version number, to:

Source Code Compliance Team
Microsoft Corporation
One Microsoft Way
Redmond, WA 98052
USA
```
