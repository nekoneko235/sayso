"""Boundary converting official SDK recognition results and events into domain types."""

from amivoice import RecognitionResult

from sayso.stt.models import FinalEvent, TranscriptToken


def final_event_from_sdk_result(result: RecognitionResult) -> FinalEvent:
    """Convert an official SDK RecognitionResult into a FinalEvent.

    A single utterance keeps that utterance's text. Long audio returns several
    utterances; their tokens are concatenated, and the text is the overall
    `result.text` when AmiVoice supplied one.
    """

    tokens: list[TranscriptToken] = []
    for utterance in result.results:
        for item in utterance.tokens:
            if not item.written or item.written == "...":
                continue
            tokens.append(
                TranscriptToken(
                    written=item.written,
                    confidence=item.confidence,
                    spoken=item.spoken,
                    starttime=item.starttime,
                    endtime=item.endtime,
                )
            )
    if len(result.results) == 1:
        text = result.results[0].text
    elif result.results:
        text = result.text or "".join(utterance.text for utterance in result.results)
    else:
        text = result.text

    raw_code = result.data.get("code")
    raw_message = result.data.get("message")
    return FinalEvent(
        text=text,
        tokens=tokens,
        raw=dict(result.data),
        code=raw_code if isinstance(raw_code, str) else "",
        message=raw_message if isinstance(raw_message, str) else "",
        utterance_id=result.utterance_id,
    )
