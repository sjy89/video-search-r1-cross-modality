"""合并 refine 头到 policy checkpoint。

把一个单独的头（refine_head.safetensors，16 个 refine key）覆盖到一个完整
checkpoint 上，生成可加载的完整 checkpoint。

用法：
  python merge_heads.py <policy_checkpoint目录> <refine_head.safetensors> <输出目录>
"""
import os
import shutil
import sys

from safetensors.torch import load_file, save_file


def main():
    policy_dir = sys.argv[1]
    head_path = sys.argv[2]
    out_dir = sys.argv[3]

    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    shutil.copytree(policy_dir, out_dir)

    saved = load_file(os.path.join(out_dir, "model.safetensors"))
    head = load_file(head_path)
    for k, v in head.items():
        saved[k] = v
    save_file(saved, os.path.join(out_dir, "model.safetensors"), metadata={"format": "pt"})
    print(f"已合并 {len(head)} 个 refine key 到 {out_dir}")


if __name__ == "__main__":
    main()
