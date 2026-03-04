"""
配置模块
包含默认路径配置和参数解析
"""
import argparse
import os


# 默认目录配置
DEFAULT_DIRS = {
    1: {
        "input": "/mnt/huawei_deepcad/onepb/shards_task",
        "output": "/mnt/huawei_deepcad/siglip2_features"
    },
    3: {
        "input": "/mnt/huawei_deepcad/onepb/shards_task_3ch",
        "output": "/mnt/huawei_deepcad/siglip2_features_3ch"
    }
}


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="Distributed SigLIP2 Feature Extraction")
    parser.add_argument(
        "--ray_address",
        type=str,
        default="auto",
        help="Ray address. Use 'auto' to connect via local raylet.",
    )
    parser.add_argument(
        "--input_channels",
        type=int,
        default=1,
        help="Input image channels hint used for default dirs (e.g., 1/2/3).",
    )
    parser.add_argument("--input_dir", type=str, default=None, 
                        help="Directory containing JSON shards. Default: auto-select based on --input_channels")
    parser.add_argument(
        "--input_root",
        type=str,
        default=None,
        help="Root directory containing shards_task_ch*/ folders for batch channel mode.",
    )
    parser.add_argument(
        "--channel_list",
        type=str,
        default=None,
        help="Comma-separated channel counts, e.g. '2,4,5'. Used with --input_root.",
    )
    parser.add_argument("--output_dir", type=str, default=None, 
                        help="Directory to save output NPY files. Default: auto-select based on --input_channels")
    parser.add_argument("--ar_strategy", type=str, choices=['crop', 'warp', 'tile'], default='crop',
                        help="Strategy for handling non-square aspect ratios")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size for inference")
    parser.add_argument("--num_gpus", type=int, default=None,
                        help="Number of GPUs to use (default: use all available GPUs)")
    parser.add_argument("--cpus_per_actor", type=int, default=32,
                        help="Number of CPUs per actor")
    return parser.parse_args()


def get_default_dirs(input_channels: int):
    """根据 input_channels 获取默认目录"""
    return DEFAULT_DIRS.get(input_channels, DEFAULT_DIRS[1])


def get_output_filename(json_path: str) -> str:
    """生成输出文件名"""
    shard_name = os.path.splitext(os.path.basename(json_path))[0]
    return f"features_{shard_name}.npy"


def parse_channel_list(channel_list_text: str) -> list[int]:
    """解析 channel_list 文本。"""
    channels: list[int] = []
    for token in channel_list_text.split(","):
        value = token.strip()
        if not value:
            continue
        channels.append(int(value))
    return sorted(set(channels))


def build_input_dirs(input_root: str, channel_list_text: str) -> list[str]:
    """构建批量输入目录列表。"""
    channels = parse_channel_list(channel_list_text)
    if not channels:
        raise ValueError("channel_list is empty")
    dirs: list[str] = []
    for channel in channels:
        dirs.append(os.path.join(input_root, f"shards_task_ch{channel}"))
    return dirs

