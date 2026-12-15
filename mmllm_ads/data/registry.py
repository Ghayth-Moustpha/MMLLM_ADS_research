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
    verify_size: bool = True  # HTTP files: on-disk size must equal `size`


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


SAFEAUTO_RAW = "https://raw.githubusercontent.com/AI-secure/SafeAuto/7f36829bc6a198742c86cde54ea6a59aab8d569a"  # pinned commit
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
                # Official training set: 39,209 images (NOT torchvision's GTSRB-Training_fixed.zip)
                RemoteFile(
                    "GTSRB_Final_Training_Images.zip",
                    276_294_756,
                    url=f"{GTSRB_BASE}/GTSRB_Final_Training_Images.zip",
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
            "16,390 clips + per-clip info JSON with action/justification text and "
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
            ),
            notes=(
                "Thesis split: BDDX_Processed only (16,390), 80/20 at clip level -> 13,112 / 3,278.",
            ),
        ),
        Dataset(
            name="bddx-test",
            level="L2 (optional, NOT used by the thesis)",
            description="SafeAuto's BDDX_Test (the 2,123-sample split common in the literature). "
            "The thesis explicitly does not evaluate on it; only for extra comparisons.",
            hf_repo="javyduck/SafeAuto-BDDX",
            files=(
                RemoteFile(
                    "BDDX_Test.tar",
                    781_383_680,
                    sha256="241dd57d5dc3acad7d0b6b402fbf6fb3a09f9b08d460bc6f995b3fba326df768",
                ),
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
                    url=f"{SAFEAUTO_RAW}/data/drivelm_val_answers.json",
                    extract=False,
                ),
                # SafeAuto's evaluated val set (685 key-frames with a full 6-step future):
                # defines the denominator of the SafeAuto behaviour-accuracy protocol.
                RemoteFile(
                    "conversation_drivelm_val.json",
                    1_598_943,
                    url=f"{SAFEAUTO_RAW}/data/conversation/drivelm/conversation_drivelm_val.json",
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
