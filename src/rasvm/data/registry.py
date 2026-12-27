"""Pinned dataset files.

Every file the experiments read is listed here with its SHA-256. A run refuses to start if any
file differs, so results cannot silently depend on a different copy of the data.

The digests were computed from the copies the project started from. Whether those copies are
byte-identical to the current official archives has not been confirmed yet (see the README);
`tests/test_movielens.py` and `tests/test_jester.py` check the structural facts documented by
the dataset authors, and the `data-check` workflow compares against the official downloads.

References:
    Harper and Konstan 2015, https://doi.org/10.1145/2827872
    Goldberg et al. 2001, https://doi.org/10.1023/A:1011419012209
    Schnabel et al. 2016, https://proceedings.mlr.press/v48/schnabel16.html
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Archive:
    url: str
    # basename inside the archive -> expected SHA-256 of that file
    files: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Dataset:
    name: str
    subdir: str
    archives: tuple[Archive, ...]
    terms: str

    @property
    def files(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for archive in self.archives:
            out.update(archive.files)
        return out


ML_100K = Dataset(
    name="ml-100k",
    subdir="ml-100k",
    archives=(
        Archive(
            url="https://files.grouplens.org/datasets/movielens/ml-100k.zip",
            files={
                "README": "4883b8cf340ed0059971b33f56ad3adc88a40792108ebca3d24aafc4c82e8b52",
                "allbut.pl": "bfc6a75cbd65c74bb38a0b580dbe866af252733dfa9a65a2c4b93258774ee8a3",
                "mku.sh": "7929735c375e89a04340e34de621bf2ea643cd04b0bcda2c6f458e4be961ae71",
                "u.data": "06416e597f82b7342361e41163890c81036900f418ad91315590814211dca490",
                "u.genre": "9757e0d3e6b298159a80dd48eaf938114690e911e39af97a76949ef1663610bb",
                "u.info": "5b0a40b2e47a729ee6203063f6dcf8790c2e63f5a18663e6ee318a72c5f3c27b",
                "u.item": "553841ebc7de3a0fd0d6b62a204ea30c1e651aacfb2814c7a6584ac52f2c5701",
                "u.occupation": "cd5fbec9afe345d993a62fc7817df1a4a9079c4feb267b3118763b8fd942137d",
                "u.user": "f120e114da2e8cf314fd28f99417c94ae9ddf1cb6db8ce0e4b5995d40e90e62c",
                "u1.base": "ce253ec86c448b44fb3ba9a30d12dcfc2e9210cbde71efada3730c22e9ac212a",
                "u1.test": "18c6014a4b2c7324f250a63f8904a7b16b2b19f911129e346141507b0cbac950",
                "u2.base": "6c06f0b5df4b256da1a994f3ac66edc8da4d3f09bc9282df6b14d893366d703e",
                "u2.test": "4de658d1e04ed9104629509a2e2528fce833ac8e048280183f1df167632038c3",
                "u3.base": "afdc155c291c6edc41c0407e39d7462eb98d341e064f0b0a12175b80b3c4af5d",
                "u3.test": "0f548b51c78327de4c156461d3e430b7e5579fe2b5681586a59416e48fd35f6d",
                "u4.base": "219f0f4d40dfe9c5141d425f53fa91ee23ed275f14e280bbf1b50117afb064ca",
                "u4.test": "7c02ad0a1e7ab1083c8b9d4b627203a051dd7b5eab46d99fa44de33470de8db9",
                "u5.base": "a9574e59ce961eec2121627760b6e9b0974ce1637b3fe69ac32cb14a4bfab485",
                "u5.test": "351cc52e0d15b6c721466276fc24671d40936899e3d01fadeaf312915b8c5634",
                "ua.base": "67b5bcdb380c29f85d56a012ecd88612ae020f30a6730d117a334ee8203b91f2",
                "ua.test": "d0497e202417720f57a184ec8c66be2d1afa4ff41bb53787c57b28d6bf79bc42",
                "ub.base": "237254d253b6ad7de84f919d041055428646254f34ed8f562703c899430cd881",
                "ub.test": "d54a72d05730d5892062734b2bec73e976f9b713d18c828a18b968d6cce442da",
            },
        ),
    ),
    terms="GroupLens terms: research use, no redistribution, cite Harper and Konstan (2015).",
)

JESTER_1 = Dataset(
    name="jester-1",
    subdir="jester-1",
    archives=(
        Archive(
            url="https://eigentaste.berkeley.edu/dataset/jester_dataset_1_1.zip",
            files={
                "jester-data-1.xls": (
                    "ff4ae5462a7fffc11002a7695f5b3907e8d10b5660de677016d45933ca4f681d"
                ),
            },
        ),
        Archive(
            url="https://eigentaste.berkeley.edu/dataset/jester_dataset_1_2.zip",
            files={
                "jester-data-2.xls": (
                    "bb039e58b17a305aa2f9439475ebe45d0c35d71c8cec561272e4c58369b7c584"
                ),
            },
        ),
        Archive(
            url="https://eigentaste.berkeley.edu/dataset/jester_dataset_1_3.zip",
            files={
                "jester-data-3.xls": (
                    "4c092d1963b9ad0ea69d8bd863c533276519bd61d43ee95770e9f75747eac3fd"
                ),
            },
        ),
    ),
    terms="Jester dataset 1 (Goldberg et al. 2001), free for research use; cite Eigentaste.",
)

COAT = Dataset(
    name="coat",
    subdir="coat",
    archives=(
        Archive(
            url="https://www.cs.cornell.edu/~schnabts/mnar/coat.zip",
            files={
                "train.ascii": "a87bd9e7eaf3b89f976df3f25d4aa5d5d871be8a00b58947df9e6e015559bd37",
                "test.ascii": "de6714ab105a5e0be8166be7fd313901b29f9a09c3bea307901457d1d71847e6",
                "item_features.ascii": (
                    "edea8217ec5606779b4d3bf819f7591dc63bcd5194d619e8048c2322d07630b1"
                ),
            },
        ),
    ),
    terms="Coat (Schnabel et al. 2016), CC BY-NC 4.0; not redistributed; cite the ICML 2016 paper.",
)

DATASETS: dict[str, Dataset] = {d.name: d for d in (ML_100K, JESTER_1, COAT)}
