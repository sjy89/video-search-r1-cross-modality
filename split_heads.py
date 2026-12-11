"""拆分 checkpoint：把 refine 头（16 个 key）从完整 checkpoint 中抽出来。

三个 checkpoint 的 VLM 完全一致（已验证），只有 refine 头不同。
policy 文件夹放完整 unified-policy checkpoint（含统一头，可直接加载）；
文本头/图片头放各自的 refine 16 key，用 merge.py 覆盖到 policy 上即可。

用法：
  python split_heads.py <源checkpoint> <输出头目录>
  输出 <输出头目录>/refine_head.safetensors（16 个 refine key）
"""
import os
import sys

from safetensors.torch import load_file, save_file


def main():
    src = sys.argv[1]
    out_dir = sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)

    w = load_file(os.path.join(src, "model.safetensors"))
    refine = {k: v for k, v in w.items() if k.startswith("refine_")}
    print(f"{os.path.basename(src)}: 抽出 {len(refine)} 个 refine key")

    out_path = os.path.join(out_dir, "refine_head.safetensors")
    save_file(refine, out_path, metadata={"format": "pt"})
    print(f"  写入 {out_path}")


if __name__ == "__main__":
    main()
