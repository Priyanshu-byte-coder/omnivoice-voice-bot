"""
Raw PCM serializer for Pipecat WebSocket transport.
Treats incoming binary WebSocket messages as raw 16kHz int16 mono PCM.
Outputs audio as raw int16 PCM bytes (no protobuf needed in browser).
"""

import struct
from pipecat.frames.frames import AudioRawFrame, Frame, InputAudioRawFrame, OutputAudioRawFrame
from pipecat.serializers.base_serializer import FrameSerializer


class RawAudioSerializer(FrameSerializer):
    """
    In:  raw binary (int16 PCM, 16kHz mono) → InputAudioRawFrame
    Out: OutputAudioRawFrame → raw binary (int16 PCM)
    """

    def __init__(self, sample_rate: int = 16000, num_channels: int = 1):
        super().__init__()
        self._sample_rate = sample_rate
        self._num_channels = num_channels

    async def serialize(self, frame: Frame) -> bytes | str | None:
        if isinstance(frame, OutputAudioRawFrame):
            return frame.audio
        return None

    async def deserialize(self, data: bytes | str) -> Frame | None:
        if isinstance(data, bytes) and len(data) > 0:
            return InputAudioRawFrame(
                audio=data,
                sample_rate=self._sample_rate,
                num_channels=self._num_channels,
            )
        return None
