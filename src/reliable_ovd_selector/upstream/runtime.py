import os
import sys
import json
import torch
import torch.distributed as dist
from pathlib import Path
from datetime import timedelta
import tempfile
import shutil
import time

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


def safe_write_json(obj, out_path: str):
    out_path = str(out_path)
    out_dir = os.path.dirname(out_path) or "."
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=out_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj if obj is not None else [], f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        shutil.move(tmp, out_path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def safe_read_json_list(path: str):
    if not path or (not os.path.isfile(path)):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            x = json.load(f)
        return x if isinstance(x, list) else []
    except Exception:
        return []


def safe_write_jsonl(rows, out_path: str):
    out_path = str(out_path)
    out_dir = os.path.dirname(out_path) or "."
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".jsonl", dir=out_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            f.flush()
            os.fsync(f.fileno())
        shutil.move(tmp, out_path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def safe_read_jsonl_list(path: str):
    if not path or (not os.path.isfile(path)):
        return []
    out = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    obj = json.loads(s)
                    if isinstance(obj, dict):
                        out.append(obj)
        return out
    except Exception:
        return []


class _SimplePBar:
    def __init__(self, total: int, desc: str = "", file=None, every: int = 10):
        self.total = int(total) if total is not None else 0
        self.desc = str(desc)
        self.file = file or sys.stdout
        self.every = max(1, int(every))
        self.n = 0
        self._last_postfix = ""
        self._write(f"{self.desc} 0/{self.total}" if self.total > 0 else f"{self.desc} started")

    def _write(self, msg: str):
        try:
            self.file.write(msg + "\n")
            self.file.flush()
        except Exception:
            print(msg)

    def update(self, inc: int = 1):
        self.n += int(inc)
        if self.total > 0:
            if (self.n % self.every) == 0 or self.n >= self.total:
                msg = f"{self.desc} {self.n}/{self.total}"
                if self._last_postfix:
                    msg += f" | {self._last_postfix}"
                self._write(msg)
        else:
            if (self.n % self.every) == 0:
                msg = f"{self.desc} {self.n}"
                if self._last_postfix:
                    msg += f" | {self._last_postfix}"
                self._write(msg)

    def set_postfix_str(self, s: str):
        self._last_postfix = str(s)

    def close(self):
        self._write(f"{self.desc} done ({self.n}/{self.total})" if self.total > 0 else f"{self.desc} done ({self.n})")


def make_pbar(total: int, desc: str, enable: bool = True):
    if not enable:
        return None
    if total is None:
        total = 0
    if tqdm is not None:
        return tqdm(
            total=int(total),
            desc=str(desc),
            unit="img",
            dynamic_ncols=True,
            leave=True,
            ncols=0,
            ascii=True,
            file=sys.stdout,
            mininterval=0.1,
            smoothing=0.0,
        )
    return _SimplePBar(total=int(total), desc=str(desc), file=sys.stdout, every=10)


def ddp_setup_if_possible():
    if "LOCAL_RANK" in os.environ or "RANK" in os.environ:
        local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
        rank = int(os.environ.get("RANK", local_rank))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl", init_method="env://", timeout=timedelta(seconds=1800))
        torch.cuda.set_device(local_rank)
        return True, rank, local_rank, world_size
    return False, 0, 0, 1


def is_rank0():
    return (not dist.is_initialized()) or (dist.get_rank() == 0)


def barrier():
    if dist.is_initialized():
        dist.barrier()


def imgs(p):
    p = Path(p)
    if p.is_file():
        return [p]
    out = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]:
        out.extend(p.glob(ext))
    return sorted(out)


def shard_list(items, world_size, rank):
    return items[rank::world_size]


def _now():
    return time.perf_counter()


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
