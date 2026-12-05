from .rtmpose import RTMPose


class DWPose(RTMPose):
    """DWPose whole-body pose estimation."""

    repo_id = "bukuroo/DWPose-ONNX"
    model_slug = "dwpose"
    identifiers = ("ll",)
    default_identifier = "ll"
    default_keypoint_count = 133
