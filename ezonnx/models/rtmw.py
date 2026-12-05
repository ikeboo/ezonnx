from .rtmpose import RTMPose


class RTMW(RTMPose):
    """RTMW whole-body pose estimation."""

    repo_id = "bukuroo/RTMW-ONNX"
    model_slug = "rtmw"
    identifiers = ("l-384", "m-256", "l-256", "x-384")
    default_identifier = "l-384"
    default_keypoint_count = 133
