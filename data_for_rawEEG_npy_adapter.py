import os
import json
from bisect import bisect_right
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset


def _resolve_task_root(task_root: str) -> str:

    meta_here = os.path.join(task_root, "meta.json")
    memmap_meta = os.path.join(task_root, "memmap_v1", "meta.json")

    if os.path.isfile(meta_here):
        return task_root
    if os.path.isfile(memmap_meta):
        return os.path.join(task_root, "memmap_v1")

    raise FileNotFoundError(
        f"Could not find meta.json under:\n"
        f"  {meta_here}\n"
        f"  {memmap_meta}"
    )


class _SingleTaskNPYDataset(Dataset):

    def __init__(
        self,
        task_root: str,
        phase: str,
        tokenizer,
        subject: str = "ALL",
        eeg_type: str = "GD",
        bands: Optional[Sequence[str]] = None,
        setting: str = "unique_sent",
    ):
        super().__init__()
        self.task_root = _resolve_task_root(task_root)
        self.phase = phase
        self.tokenizer = tokenizer
        self.subject = subject
        self.eeg_type = eeg_type
        self.bands = list(bands) if bands is not None else None
        self.setting = setting

        meta_path = os.path.join(self.task_root, "meta.json")
        with open(meta_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)

        phase_dir = os.path.join(self.task_root, phase)
        if not os.path.isdir(phase_dir):
            raise FileNotFoundError(f"Missing phase directory: {phase_dir}")

        # rawEEG.npy를 우선 사용
        raw_path = os.path.join(phase_dir, "rawEEG.npy")
        old_path = os.path.join(phase_dir, "input_embeddings.npy")

        if os.path.isfile(raw_path):
            self.raw_eeg = np.load(raw_path, mmap_mode="r")
        elif os.path.isfile(old_path):
            self.raw_eeg = np.load(old_path, mmap_mode="r")
        else:
            raise FileNotFoundError(
                f"Neither rawEEG.npy nor input_embeddings.npy found in {phase_dir}"
            )

        self.sent_level_eeg = np.load(
            os.path.join(phase_dir, "sent_level_EEG.npy"), mmap_mode="r"
        )
        self.input_attn_mask = np.load(
            os.path.join(phase_dir, "input_attn_mask.npy"), mmap_mode="r"
        )
        self.input_attn_mask_invert = np.load(
            os.path.join(phase_dir, "input_attn_mask_invert.npy"), mmap_mode="r"
        )
        self.target_ids = np.load(
            os.path.join(phase_dir, "target_ids.npy"), mmap_mode="r"
        )
        self.target_mask = np.load(
            os.path.join(phase_dir, "target_mask.npy"), mmap_mode="r"
        )

        seq_len_path = os.path.join(phase_dir, "seq_len.npy")
        self.seq_len = np.load(seq_len_path, mmap_mode="r") if os.path.isfile(seq_len_path) else None

        # subject slice fallback
        subject_key = subject
        if subject_key == "ALL" and setting != "unique_sent":
            subject_key = setting

        phase_meta = self.meta.get("phases", {}).get(phase, {})
        subject_slices = phase_meta.get("subject_slices", {})

        if subject_key in subject_slices:
            start = int(subject_slices[subject_key]["start"])
            length = int(subject_slices[subject_key]["length"])
            self.start = start
            self.length = length
        else:
            self.start = 0
            self.length = int(self.raw_eeg.shape[0])

        # 저장된 raw shape 체크
        sample_raw = self.raw_eeg[self.start]

        # [L, C, W]로 저장된 경우만 permute
        self.permute_lcw_to_clw = (
            sample_raw.ndim == 3 and sample_raw.shape[0] == 56 and sample_raw.shape[1] == 105
        )

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        real_idx = self.start + idx

        sent_level = torch.tensor(self.sent_level_eeg[real_idx], dtype=torch.float32)
        raw = torch.tensor(self.raw_eeg[real_idx], dtype=torch.float32)
        # old model expects [C, L, W]
        if self.permute_lcw_to_clw:
            raw = raw.permute(1, 0, 2).contiguous()

        attn = torch.tensor(self.input_attn_mask[real_idx])
        attn_inv = torch.tensor(self.input_attn_mask_invert[real_idx])
        tgt_ids = torch.tensor(self.target_ids[real_idx], dtype=torch.long)
        tgt_mask = torch.tensor(self.target_mask[real_idx], dtype=torch.long)

        if self.seq_len is not None:
            real_length = int(self.seq_len[real_idx])
        else:
            # fallback from mask
            real_length = int(attn.sum().item())

        return (
            sent_level,
            raw,
            attn,
            attn_inv,
            tgt_ids,
            tgt_mask,
            real_length,
        )


class ZuCo_dataset(Dataset):

    def __init__(
        self,
        input_dataset_dicts: Union[str, List[str]],
        phase: str,
        tokenizer,
        subject: str = "ALL",
        eeg_type: str = "GD",
        bands: Optional[Sequence[str]] = None,
        setting: str = "unique_sent",
        **kwargs,
    ):
        super().__init__()

        if isinstance(input_dataset_dicts, str):
            input_dataset_dicts = [input_dataset_dicts]

        self.datasets: List[_SingleTaskNPYDataset] = []
        self.cum_lengths: List[int] = []

        running = 0
        print(f'[INFO]loading {len(input_dataset_dicts)} task datasets')

        for task_root in input_dataset_dicts:
            ds = _SingleTaskNPYDataset(
                task_root=task_root,
                phase=phase,
                tokenizer=tokenizer,
                subject=subject,
                eeg_type=eeg_type,
                bands=bands,
                setting=setting,
            )
            self.datasets.append(ds)
            running += len(ds)
            self.cum_lengths.append(running)

            phase_name = "train" if phase == "train" else phase
            print(f'[INFO]initializing a {phase_name} set...')
            print(f'++ adding task to dataset, now we have: {running}')

        if len(self.datasets) == 0:
            raise ValueError("No task datasets were provided.")

    def __len__(self) -> int:
        return self.cum_lengths[-1]

    def __getitem__(self, idx: int):
        ds_idx = bisect_right(self.cum_lengths, idx)
        prev_cum = 0 if ds_idx == 0 else self.cum_lengths[ds_idx - 1]
        local_idx = idx - prev_cum
        return self.datasets[ds_idx][local_idx]