<p align="center">
  <img src="assets/yraae.png" width="96" alt="YRAAE Icon" />
</p>

<h1 align="center">YRAAE (ユラーエ)</h1>
<p align="center"><b>YouTube Real-Time AI Audio Enhancer</b></p>

<p align="center">
  YouTubeなどの非可逆圧縮音楽（Opus / AAC等）を、ローカルGPU上の <b>Apollo（FP16）</b> と<br/>
  DSEE型の位相安全な <b>Additive High-Band</b> 処理でリアルタイム音質補完するWindows 11向けデスクトップアプリ
</p>

---

## 主な特徴

- **DSEE型の位相安全な高域補完（Additive High-Band）**
  - カットオフ周波数（初期値 `12 kHz`、6〜18 kHz可変）の遷移帯域（±1.5 kHz以内）より下の低域・中域（ボーカルや主要楽器）は、AI処理側では原音をそのまま保持します（※仕上げDSPがONのときは後段でEQ／Exciter／ステレオ幅とソフトリミッターが掛かります。原音との純粋比較は `D` キーでDSPをOFFにしてください）。
  - カットオフより上では極座標の非減少振幅ターゲット（STFT 領域で $|Y| = |D| + m \cdot \max(|W| - |D|, 0)$）を採用し、AI出力が原音と逆位相になっても原音成分を打ち消さずに高域成分を上乗せします（※Apollo は内部 44.1 kHz 動作のため、20〜22 kHz 付近の超超高域にはリサンプリング帯域上限があります）。
- **軽量・低VRAM・リアルタイム動作**
  - NVIDIA GPU（RTX 3060 12GB 実測）で **FP16推論 RTF ≈ 0.29〜0.31（約3.2〜3.4倍速）・VRAM 約618 MB**。
  - チャンク処理および適応プリバッファの特性上、音声出力には **約 1.2〜3.2 秒の一定遅延**（`quality` で無音開始時約 2.3 秒、有音開始時は初回推論時間分が加算され約 2.8〜3.1 秒）が生じます（音楽リスニング重視設計）。
  - 前後コンテキストパディング＋コサイン窓オーバーラップ合成、適応プリバッファ待機、帯域制限 16-tap Kaiser-sinc による定常時双方向クロックドリフト補正（±1,500 ppm・クロック一致時は等倍パススルー）により、繋ぎ目ノイズやアンダーランを抑えます。
  - 無音時（一時停止中）はGPU推論を自動スキップして省電力待機します。
- **遅延ズレなしの一瞬 ON / OFF 比較**
  - 原音（Dry）とAI補完音（Wet）をサンプル単位で完全同期保持しており、`Space` キー1つで遅延ズレ・クリックノイズなしに聴き比べできます。
- **CLIコンソール風デスクトップGUI（PySide6）**
  - 30 fps **リアルタイム・デュアル周波数スペクトラム**（原音＝アンバー破線 vs 処理後＝蛍光グリーン実線・音量適用前＋補完帯域ハイライト）＆ LEDステレオメーター。
  - **仕上げDSP（ゼロ遅延）**：2×オーバーサンプリング・ハーモニック・エキサイター（折り返しノイズ抑制）、3バンドEQ（80 Hz / 3.5 kHz / 14 kHz）、Mid/Sideステレオ広がり。
  - **メディア再生バー＆音量バー（Windows SMTC連携）**：再生中アプリの検出表示、曲名・アーティスト・倍速表示、シークバー、再生／一時停止、`±5s` スキップ、滑らかなマスター出力音量＆ミュート切替。
  - 設定は `config.json` にアトミック保存され、診断ログは `%LOCALAPPDATA%\YRAAE\logs\yraae.log` に出力されます。

---

## 仕組み（アーキテクチャ）

```text
ブラウザ（YouTube等）
   │  ※Windows 11「音量ミキサー」でブラウザの出力先のみ CABLE Input に指定
   ▼
[ VB-Cable（仮想オーディオデバイス）]
   │  WASAPI Input (48 kHz / Stereo)
   ▼
[ YRAAE（ローカルPython + NVIDIA CUDA GPU）]
   ├─ スライディング窓（前後パディング）→ Apollo FP16 推論 → 位相安全 Additive High-Band → Overlap-Add
   ├─ Dry / Wet 完全同期リングバッファ＋プリバッファ＋双方向ドリフト補正 → 20 msクリックレス ON/OFF 切替
   └─ 仕上げDSP（2x Exciter / 3-Band EQ / Stereo Width / Soft Limiter）→ マスター音量
   │  WASAPI Output (48 kHz / Stereo)
   ▼
[ 外部DAC / ヘッドホン / スピーカー ]
```

---

## 動作環境

- **OS**：Windows 11（64-bit）
- **GPU**：CUDA対応 NVIDIA GPU（VRAM 4 GB以上推奨 / RTX 3060 12GB で動作確認済み）
  - ※CPUのみ（内蔵GPU含む）ではリアルタイム推論の速度要件を満たせないため、実用には NVIDIA CUDA GPU が必要です。
- **ソフトウェア**：
  - Python 3.11 〜 3.13（64-bit、公式サイト等からインストール）
  - Git（https://git-scm.com/）
  - **VB-Cable**（無料仮想オーディオドライバ：https://vb-audio.com/Cable/）
  - *(任意)* **FFmpeg**：CLI検証ツール `step2_realtime.py --simulate-file` で FLAC/WAV 以外の音源（MP3/M4A/Opus等）を読み込む場合や `--sim-opus` を使う場合に必要です（通常のリアルタイムGUI利用には不要）。

---

## セットアップ手順

### 1. VB-Cable の導入（初回のみ）
1. https://vb-audio.com/Cable/ から Windows用 `VBCABLE_Driver_Pack` をダウンロードして展開
2. `VBCABLE_Setup_x64.exe` を右クリック → **「管理者として実行」** → `Install Driver` → **PCを再起動**
3. Windows の既定の出力デバイスを普段のスピーカー／外部DACに戻しておく
4. ブラウザ（Chrome / Edge等）でYouTubeを再生した状態で、**設定 → システム → サウンド → 音量ミキサー** を開き、ブラウザの出力デバイスを **`CABLE Input (VB-Audio Virtual Cable)`** に変更
   - ※可能であれば `mmsys.cpl` で `CABLE Input` / `CABLE Output` とも **24bit / 48000 Hz** に統一しておくとOS側リサンプリングなしで最高音質になります。

### 2. YRAAE のインストール（ワンクリック）
1. このリポジトリをクローンまたはZIPダウンロードして展開
   ```powershell
   git clone https://github.com/makura-115/YRAAE.git
   cd YRAAE
   ```
2. フォルダ内の **`setup.bat`** をダブルクリック
   - `.venv` 作成 → CUDA版PyTorch＆依存ライブラリ導入（`pip check` 検証含む） → 固定コミット版の公式 `JusperLee/Apollo` コード取得 → SHA-256検証済み重み取得＋ロード確認 → 専用アイコン付き **`YRAAE.exe`** のローカルビルドまで自動で行われます（初回はPyTorch約2.7 GBのダウンロードに数分かかります）。
   - 最後にデスクトップ／スタートメニューへのショートカット登録も選べます。

### 3. 起動
- **出力 DAC 互換性**：アプリ内部ストリームは 48 kHz / Stereo（WASAPI 共有モード + OS 側 `auto_convert`）で動作するため、Windows 側が 96 / 192 / 384 kHz に設定された USB DAC ともそのまま接続できます。
- **起動と診断ログ**：`YRAAE.exe` 起動後は自動で `CABLE Output` → `Apollo FP16` → 既定の出力デバイスへ接続されます（VB-Cable 以外の入力や `config.json` 破損時は誤録音防止のため自動起動を保留し待機します）。起動失敗や実行時エラーは `%LOCALAPPDATA%\YRAAE\logs\yraae.log` に記録され、致命的クラッシュ時はエラーダイアログを表示します。

*(※コンソール版で動かしたい場合は `run_realtime.bat` も利用できます)*

---

## キーボードショートカット（GUI上）

| キー | 動作 |
| :--- | :--- |
| **`Space`** / **`B`** | **AI補完 ON ↔ OFF（遅延同期バイパス比較）** |
| **`D`** | 仕上げDSP（Exciter / EQ / Width）ON ↔ OFF |
| **`M`** | 補完モード切替（`ADDITIVE` → `CROSSOVER` → `FULLBAND`） |
| **`[`** / **`]`** | クロスオーバー周波数 `-1 kHz` / `+1 kHz`（6〜18 kHz） |
| **`+`** / **`-`** | 補完の強さ（Wet Mix）`+5%` / `-5%` |
| **`K`** / **`P`** | メディア再生 / 一時停止（Windows SMTC連携） |
| **`←`** / **`→`** | メディア `-5秒` / `+5秒` シーク（対応アプリのみ） |
| **`↑`** / **`↓`** | マスター出力音量 `+5%` / `-5%` |

---

## ライセンス・クレジット

- 本リポジトリに含まれる自作コード（GUI・リアルタイムパイプライン・DSP・ランチャー）：**MIT License**（[LICENSE](LICENSE)）
- **AIモデル（自動取得・SHA-256検証）**：
  - **Official Apollo（既定・256-dim）**：[JusperLee/Apollo](https://github.com/JusperLee/Apollo)（Kai Li et al., **CC BY-SA 4.0**）
  - **Universal Apollo（任意・384-dim）**：GUI から `Universal Apollo (384-dim)` を選択した際に `Sucial/MSST-WebUI`（Hugging Face リポジトリ上は **CC BY-NC-SA 4.0** 表示）から初回自動取得されます。非商用・個人利用の範囲でご使用ください。
  - 本リポジトリはモデル重みおよび上流ソースコードを再配布せず、セットアップ／初回選択時に各配布元から固定リビジョン＆SHA-256検証付きで直接ダウンロードします。
- 仮想オーディオルーティング：[VB-Audio Virtual Cable](https://vb-audio.com/Cable/)（Freeware）

> **免責事項**：本ツールは非公式の個人開発プロジェクトであり、YouTube / Google LLC および Sony Group Corporation とは一切関係ありません。PC上で再生中の音声をローカルでリアルタイム処理するものであり、動画・音声のダウンロードや保存機能は備えていません。各サービスの利用規約を遵守のうえ個人利用の範囲でご使用ください。
