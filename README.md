# WarpGS

![学習済みのLegoシーンをカメラが一周する3D Gaussian Splattingのデモ](assets/demo/orbit.gif)

*本リポジトリのコードでトレーニングしたNeRF Synthetic の Lego シーン*

WarpGS は、3D Gaussian Splatting（3DGS）の描画と逆伝播を [NVIDIA Warp](https://github.com/NVIDIA/warp) (PythonからCUDA C++にJITコンパイルするライブラリ)で自作した個人開発プロジェクトです。

データセットからモデルを学習し、結果を PLY に保存して、ビューアで自由に視点を動かせます。

## 開発の動機

私は2026年春頃に、初めて3DGSに関連する[論文](https://jianghanxiao.github.io/phystwin-web/)と[プログラム](https://github.com/jianghanxiao/phystwin)を実行してみて、3DGSの精度に驚いて感動しました。そこでアルゴリズムを自分で実装してみたいと思ったため、まずはOpenGLを学びながらレンダラーを作成しました．

最初は、点群ビューアから作成し、PyTorchでラスタライズする実装、Nvidia Warpを使って最適化する実装、論文通りタイルベースでラスタライズする実装と段階的に開発しました。(viewers/ディレクトリで01~05と順番に命名しています。)

その後、自作したタイルベースラスタライザをもとに逆伝播カーネル [src/warpgs/my_warp_rasterizer.py](src/warpgs/my_warp_rasterizer.py) を作成し、3DGSをトレーニングできるようにしました。

## 主要なコード

| ファイル | 役割 |
| --- | --- |
| [`viewers/`](viewers/) | 点群表示からタイルベースの3DGS描画まで、段階的に実装した5つのビューア |
| [`src/warpgs/my_warp_rasterizer.py`](src/warpgs/my_warp_rasterizer.py) | NVIDIA Warpによるタイル描画と、学習に使う逆伝播の実装 |
| [`src/warpgs/train.py`](src/warpgs/train.py) | 画像からの3DGS学習・評価と、学習済みモデルのPLY出力 |

## 実行方法

[学習済みモデル](assets/models/final.ply)を同梱しているので、学習やデータセットのダウンロードなしでビューアを試せます。[uv](https://docs.astral.sh/uv/getting-started/installation/) を用意し、リポジトリのルートで実行します。

```powershell
uv sync --python 3.12 --locked
uv run python viewers/05_warp_tile_viewer.py
```

ビューアには **NVIDIA GPU と CUDA/OpenGL 4.3 の環境**が必要です。

NVIDIA GPU がない場合でも、OpenGL 4.3 対応環境で 
```powershell 
uv run python viewers/01_pointcloud_viewer.py
```
を実行すると、同じモデルを点群として表示できます。カメラは `W` `A` `S` `D`キーとマウスで操作します。

学習を試す場合は、[NeRF Synthetic データセット](https://drive.google.com/drive/folders/1cK3UDIJqKAAm7zyrxRYVFJ0BRMgrwhh4)と gsplat の CUDA 拡張が必要です。Windows 用の[セットアップスクリプト](scripts/setup_gsplat_windows.ps1)があり、学習オプションは `uv run train --help` で確認できます。

## 実装範囲とAIの利用

各ビューアと描画・逆伝播カーネルは手書きし、デバッグの一部にAIを利用しました。学習コード（`train.py`、`model.py`、`dataset.py`）と README の作成にはAIを利用しました。
