"""Pinned public ONNX artifacts for the industrial mask runtimes."""

from hashlib import file_digest

_EFFICIENTSAM_REPOSITORY = "https://huggingface.co/yunyangx/EfficientSAM"
_EFFICIENTSAM_REVISION = "d53228e3f6dee607309453f54a22c40c2a10204c"
_SAM21_REPOSITORY = "https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX"
_SAM21_REVISION = "814a066640debee5a91e70aa401fb8e17e030503"

MODEL_ASSETS = {
    "efficient-sam": {
        "efficientsam_ti.onnx": (
            f"{_EFFICIENTSAM_REPOSITORY}/resolve/{_EFFICIENTSAM_REVISION}/efficientsam_ti.onnx?download=true",
            "143c3198a7b2a15f23c21cdb723432fb3fbcdbabbdad3483cf3babd8b95c1397"),
    },
    "sam2.1-tiny": {
        name: (f"{_SAM21_REPOSITORY}/resolve/{_SAM21_REVISION}/onnx/{name}?download=true", digest)
        for name, digest in (
            ("vision_encoder_quantized.onnx", "8800fdd04b9045cb6060ba8962b83c78ce9bb0976da8f030afa073467a888524"),
            ("vision_encoder_quantized.onnx_data", "ea1f677596dc82cef0dc317d78135d892f4b26e20a4439f899aa58d84965b324"),
            ("prompt_encoder_mask_decoder_quantized.onnx",
             "a5f31dba5a7f03203dc3a130fdd7766f0fea952eb4aac1f55458549170eb51ff"),
            ("prompt_encoder_mask_decoder_quantized.onnx_data",
             "fdb3179a32388267a944a416c0f992c77a138b69a4bfd94f0bbf7089430d7489"),
        )
    },
}

_ORIGINS = {
    "efficient-sam": ("https://github.com/yformer/EfficientSAM", _EFFICIENTSAM_REPOSITORY, _EFFICIENTSAM_REVISION),
    "sam2.1-tiny": ("https://github.com/facebookresearch/sam2", _SAM21_REPOSITORY, _SAM21_REVISION),
}


def artifact_sources(assets):
    return {name: {"url": url, "sha256": digest} for name, (url, digest) in assets.items()}


def model_provenance(model):
    research, repository, revision = _ORIGINS[model]
    return {"research_repository": research, "artifact_repository": repository, "artifact_revision": revision,
            "format": "ONNX", "artifacts": artifact_sources(MODEL_ASSETS[model])}


def matches(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest() == digest


def verify_assets(model, directory):
    for name, (_, digest) in MODEL_ASSETS[model].items():
        if not matches(directory / name, digest):
            raise ValueError(f"Verify or download {model}: {name} differs from the published artifact")
