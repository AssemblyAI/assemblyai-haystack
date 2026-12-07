from typing import Dict, List, Any, Optional, Union

from haystack import component, Document, default_from_dict, default_to_dict
from haystack.utils import Secret, deserialize_secrets_inplace

import assemblyai as aai

@component
class AssemblyAITranscriber:
    def __init__(self, *, api_key: Optional[Union[str, Secret]] = None):
        if isinstance(api_key, str):
            api_key = Secret.from_token(api_key)
        self.api_key = (
            api_key if api_key is not None else Secret.from_env_var("ASSEMBLYAI_API_KEY")
        )

    def to_dict(self) -> Dict[str, Any]:
        return default_to_dict(self, api_key=self.api_key.to_dict())

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AssemblyAITranscriber":
        deserialize_secrets_inplace(data["init_parameters"], keys=["api_key"])
        return default_from_dict(cls, data)

    @component.output_types(
        transcription=List[Document],
        summarization=List[Document],
        speaker_labels=List[Document],
    )
    def run(
        self,
        file_path: str,
        summarization: bool = False,
        speaker_labels: bool = False,
    ):
        config = aai.TranscriptionConfig(
            speaker_labels=speaker_labels, summarization=summarization
        )

        # Copy settings to preserve SDK options without sharing credentials.
        settings = aai.settings.copy()
        settings.api_key = self.api_key.resolve_value()
        client = aai.Client(settings=settings)
        transcriber = aai.Transcriber(client=client, config=config)
        self.transcriber = transcriber
        try:
            transcript = transcriber.transcribe(file_path)
        finally:
            client.http_client.close()

        # Not doing TypeChecking here because there is only one type of Transcript Format
        if transcript.error:
            raise ValueError(f"Could not transcribe file: {transcript.error}")


        summarization_doc = {}
        # Create summarization result doc
        if config.summarization:
            summarization_doc = {
                "summarization": [Document(content=transcript.summary)]
            }
        
        speakers_doc = {}
        # create speaker labels result doc
        if config.speaker_labels:
            speakers_doc = {
                "speaker_labels": [
                    Document(
                        content=utterance.text, meta={"speaker": utterance.speaker}
                    )
                    for utterance in transcript.utterances
                ]
            }


        # create transcription result doc
        transcription_doc = {
            "transcription": [
                Document(
                    content=transcript.text,
                    meta={
                        "transcript_id": transcript.id,
                        "audio_url": transcript.audio_url,
                    },
                )
            ]
        }

        results = {**transcription_doc, **summarization_doc, **speakers_doc}
        return results
