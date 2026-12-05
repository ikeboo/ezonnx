from .sam2 import SAM2, SAM2Decoder, SAM2Encoder


class EdgeTAMEncoder(SAM2Encoder):
    repo_id = "bukuroo/EdgeTAM-ONNX"
    model_slug = "edgetam"
    identifiers = ("default",)
    default_identifier = "default"

    feature_indices = (0, 1, 2)


class EdgeTAMDecoder(SAM2Decoder):
    repo_id = EdgeTAMEncoder.repo_id
    model_slug = EdgeTAMEncoder.model_slug
    identifiers = EdgeTAMEncoder.identifiers
    default_identifier = EdgeTAMEncoder.default_identifier
    default_mask_thresh = -0.3
    uses_original_size = False


class EdgeTAM(SAM2):
    """EdgeTAM prompt segmentation using the SAM2 interface."""

    encoder_class = EdgeTAMEncoder
    decoder_class = EdgeTAMDecoder
