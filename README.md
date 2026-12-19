<p align="center">
  <img src="assets/yraae.png" width="96" alt="YRAAE Icon" />
</p>

<h1 align="center">YRAAE (ユラーエ)</h1>
<p align="center"><b>YouTube Real-Time AI Audio Enhancer</b></p>

<p align="center">
  YouTubeなどの非可逆圧縮音楽（Opus / AAC等）を、ローカルGPU上の <b>Apollo（FP16）</b> と<br/>
  DSEE型の非破壊 <b>Additive High-Band</b> 処理でリアルタイム音質補完するWindows 11向けデスクトップアプリ
</p>

---

## 主な特徴

- **DSEE型の非破壊高域補完（Additive High-Band）**
  - カットオフ周波数（初期値 `12 kHz`、6〜18 kHz可変）より下のボーカル・楽器・SEは **100%原音のまま無加工保持**。
  - カットオフより上でも「AIが原音より削ってしまった成分」は一切消さず、**圧縮で失われた高域倍音成分だけを加算** します。
- **軽量・低VRAM・リアルタイム動作**
  - NVIDIA GPU（RTX 3060 12GB 実測）で **FP16推論 RTF ≈ 0.27（3.7倍速）・VRAM 約616 MB**。
  - 前後コンテキストパディング＋コサイン窓オーバーラップ合成により、チャンク繋ぎ目のプチノイズを排除。
  - 無音時（一時停止中）はGPU推論を自動スキップして省電力待機。
- **遅延ズレなしの一瞬 ON / OFF 比較**
  - 原音（Dry）とAI補完音（Wet）をサンプル単位で完全同期保持しており、`Space` キー1つで遅延ズレ・クリックノイズなしに聴き比べできます。
- **CLIコンソール風デスクトップGUI（PySide6）**
  - 30 fps **リアルタイム・デュアル周波数スペクトラム**（原音＝アンバー破線 vs AI補完＝蛍光グリーン実線＋補完帯域ハイライト）＆ LEDステレオメーター。
  - **仕上げDSP（ゼロ遅延）**：ハーモニック・エキサイター（AI特有ののっぺり感補正）、3バンドEQ（80 Hz / 3.5 kHz / 14 kHz）、Mid/Sideステレオ広がり。
  - **YouTube再生バー＆音量バー（Windows SMTC連携）**：曲名・チャンネル名表示、クリックで即移動できるシークバー、再生／一時停止、`±5s` スキップ、滑らかなマスター出力音量＆ミュート切替。
  - 設定は `config.json` に自動保存。

---

## 仕組み（アーキテクチャ）

```text
ブラウザ（YouTube等）
   │  ※Windows 11「音量ミキサー」でブラウザの出力先のみ CABLE Input に指定
   ▼
[ VB-Cable（仮想オーディオデバイス）]
   │  WASAPI Input (48 kHz / Stereo)
   ▼
[ YRAAE（ローカルPython + RTX GPU）]
   ├─ スライディング窓（前後パディング）→ Apollo FP16 推論 → Additive High-Band → Overlap-Add
   ├─ Dry / Wet 完全同期リングバッファ → 20 msクリックレス ON/OFF 切替
   └─ 仕上げDSP（Exciter / 3-Band EQ / Stereo Width）→ マスター音量
   │  WASAPI Output (48 kHz / Stereo)
   ▼
[ 外部DAC / ヘッドホン / スピーカー ]
```

---

## 動作環境

- **OS**：Windows 11（64-bit）
- **GPU**：CUDA対応 NVIDIA GPU（VRAM 4 GB以上推奨 / RTX 3060 12GB で動作確認済み）
- **ソフトウェア**：
  - Python 3.11 〜 3.13（公式サイト等からインストール）
  - Git（https://git-scm.com/）
  - **VB-Cable**（無料仮想オーディオドライバ：https://vb-audio.com/Cable/）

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
   - `.venv` 作成 → CUDA版PyTorch＆依存ライブラリ導入 → 公式 `JusperLee/Apollo` のコード＆重み取得 → 専用アイコン付き **`YRAAE.exe`** のローカルビルドまで自動で行われます（初回はPyTorch約2.7 GBのダウンロードに数分かかります）。
   - 最後にデスクトップ／スタートメニューへのショートカット登録も選べます。

### 3. 起動
- **`YRAAE.exe`**（またはデスクトップ／スタートメニューの **`YRAAE`**）をダブルクリックして起動します。
- 自動で `CABLE Output` → `Apollo FP16` → 既定の出力デバイス（DAC等）へ接続されます。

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
| **`K`** / **`P`** | YouTube 再生 / 一時停止（Windows SMTC連携） |
| **`←`** / **`→`** | YouTube `-5秒` / `+5秒` シーク |
| **`↑`** / **`↓`** | マスター出力音量 `+5%` / `-5%` |

---

## ライセンス・クレジット

- 本リポジトリに含まれる自作コード（GUI・リアルタイムパイプライン・DSP・ランチャー）：**MIT License**（[LICENSE](LICENSE)）
- **AIモデル（自動取得）**：
  - [JusperLee/Apollo](https://github.com/JusperLee/Apollo)（Kai Li et al., **CC BY-SA 4.0**）
  - オプションのUniversalモデル（`apollo_model_uni.ckpt`）はGUIから `Universal Apollo (384-dim)` を選択した際に初回自動取得されます。
  - 本リポジトリはモデル重みおよび上流ソースコードを再配布せず、セットアップ時に各公式配布元から直接ダウンロードします。
- 仮想オーディオルーティング：[VB-Audio Virtual Cable](https://vb-audio.com/Cable/)（Freeware）

> **免責事項**：本ツールは非公式の個人開発プロジェクトであり、YouTube / Google LLC および Sony Group Corporation とは一切関係ありません。PC上で再生中の音声をローカルでリアルタイム処理するものであり、動画・音声のダウンロードや保存機能は備えていません。各サービスの利用規約を遵守のうえ個人利用の範囲でご使用ください。
