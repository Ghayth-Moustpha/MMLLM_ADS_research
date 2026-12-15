"""Registry of the exact datasets used in the thesis.

Thesis: a lightweight general-purpose MLLM (DeepSeek-VL-1.3B, 6 GB VRAM) evaluated
at three levels of the ADS decision chain:

  Level 1  environment understanding   -> GTSRB (43 classes, 39,209 train / 12,630 test)
  Level 2  environment interpretation  -> BDD-X  (reformulated as BDD-X-MCQ, LightRAG-Driver)
  Level 3  action selection            -> DriveLM-nuScenes Graph VQA (SafeAuto behaviour protocol)

Every file is pinned to an exact source. HF files are checksum-verified by
huggingface_hub (LFS sha256); HTTP files are verified by size + md5.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RemoteFile:
    filename: str  # name inside the HF repo, or the target filename for HTTP
    size: int  # expected size in bytes (used for --check and progress)
    url: str | None = None  # plain HTTP source (None -> HF repo)
    md5: str | None = None  # for HTTP files
    sha256: str | None = None  # informational for HF files (hub verifies itself)
    extract: bool = True  # unpack .tar/.zip after download


@dataclass(frozen=True)
class Dataset:
    name: str
    level: str
    description: str
    files: tuple[RemoteFile, ...]
    hf_repo: str | None = None  # "owner/name" (repo_type=dataset)
    hf_revision: str = "main"
    gated: bool = False
    homepage: str = ""
    license_note: str = ""
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def total_size(self) -> int:
        return sum(f.size for f in self.files)


GTSRB_BASE = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370"

DATASETS: dict[str, Dataset] = {
    d.name: d
    for d in [
        Dataset(
            name="gtsrb",
            level="L1 environment understanding",
            description="German Traffic Sign Recognition Benchmark, official archives "
            "(43 classes, 39,209 train images, 12,630 official test images + GT).",
            homepage="https://benchmark.ini.rub.de/gtsrb_dataset.html",
            license_note="Free for research use (INI, Ruhr-Universitaet Bochum).",
            files=(
                RemoteFile(
                    "GTSRB-Training_fixed.zip",
                    187_490_228,
                    url=f"{GTSRB_BASE}/GTSRB-Training_fixed.zip",
                    md5="513f3c79a4c5141765e10e952eaa2478",
                ),
                RemoteFile(
                    "GTSRB_Final_Test_Images.zip",
                    88_978_620,
                    url=f"{GTSRB_BASE}/GTSRB_Final_Test_Images.zip",
                    md5="c7e4e6327067d32654124b0fe9e82185",
                ),
                RemoteFile(
                    "GTSRB_Final_Test_GT.zip",
                    99_620,
                    url=f"{GTSRB_BASE}/GTSRB_Final_Test_GT.zip",
                    md5="fe31e9c9270bbcd7b84b7f21a9d9d9e5",
                ),
            ),
        ),
        Dataset(
            name="bddx",
            level="L2 environment interpretation",
            description="BDD-X (Berkeley DeepDrive eXplanation) as processed by SafeAuto: "
            "video clips + per-clip info JSON with action/justification text and "
            "control signals (speed, course, acceleration). Source for BDD-X-MCQ.",
            hf_repo="javyduck/SafeAuto-BDDX",
            homepage="https://github.com/JinkyuKimUCB/BDD-X-dataset",
            license_note="BDD100K/BDD-X terms apply (research use).",
            files=(
                RemoteFile(
                    "BDDX_Processed.tar",
                    6_168_084_480,
                    sha256="47271890c1a1631319cb3978694abd9a302af2a36632d83846c175b19d22335a",
                ),
                RemoteFile(
                    "BDDX_Test.tar",
                    781_383_680,
                    sha256="241dd57d5dc3acad7d0b6b402fbf6fb3a09f9b08d460bc6f995b3fba326df768",
                ),
            ),
            notes=(
                "Thesis split: 80/20 at video level -> 3,278 BDD-X-MCQ test samples.",
            ),
        ),
        Dataset(
            name="drivelm",
            level="L3 action selection",
            description="DriveLM-nuScenes Graph VQA as processed by SafeAuto (train/val "
            "frames + QA), plus SafeAuto's val answer key for the high-level "
            "behaviour accuracy protocol used in the thesis.",
            hf_repo="javyduck/SafeAuto-DriveLM",
            homepage="https://github.com/OpenDriveLab/DriveLM",
            license_note="DriveLM: CC BY-NC-SA 4.0; nuScenes terms of use apply.",
            files=(
                RemoteFile(
                    "DriveLM_train.tar",
                    1_458_350_080,
                    sha256="3014293fc0a70418543153d0ba9bf0d23dcac48581230031cbad8ca8a6480aab",
                ),
                RemoteFile(
                    "DriveLM_val.tar",
                    287_006_720,
                    sha256="a3ba38b191822f77c2196f632ef5c6cbfb43ded1ba959c01f456f443b9abe2b7",
                ),
                RemoteFile(
                    "drivelm_val_answers.json",
                    1_547_299,
                    url="https://raw.githubusercontent.com/AI-secure/SafeAuto/main/data/drivelm_val_answers.json",
                    extract=False,
                ),
            ),
        ),
        Dataset(
            name="drivelm-official",
            level="L3 action selection (official release, optional)",
            description="Official DriveLM-nuScenes v1.1 from OpenDriveLab: Graph VQA "
            "JSON (train + val questions) and keyframe images (multi-camera).",
            hf_repo="OpenDriveLab/DriveLM",
            gated=True,
            homepage="https://github.com/OpenDriveLab/DriveLM",
            license_note="CC BY-NC-SA 4.0; accept the terms on the HF page first.",
            files=(
                RemoteFile("v1_1_train_nus.json", 192_961_829, extract=False),
                RemoteFile("v1_1_val_nus_q_only.json", 9_860_626, extract=False),
                RemoteFile("drivelm_nus_imgs_train.zip", 3_483_205_396),
                RemoteFile("drivelm_nus_imgs_val.zip", 704_864_335),
            ),
            notes=(
                "Gated: needs HF_TOKEN and accepting the terms at "
                "https://huggingface.co/datasets/OpenDriveLab/DriveLM",
            ),
        ),
    ]
}

# What `--all` downloads: the three datasets the thesis experiments need.
DEFAULT_SET = ("gtsrb", "bddx", "drivelm")
