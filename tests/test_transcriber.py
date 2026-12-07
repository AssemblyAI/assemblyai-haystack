import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import assemblyai as aai
import pytest
from haystack import Pipeline
from haystack.utils import Secret

from assemblyai_haystack import AssemblyAITranscriber


AUDIO_URL = "https://example.invalid/audio.mp3"


@pytest.fixture
def api(monkeypatch):
    requests = []
    transcript = {
        "id": "tid-1",
        "status": "completed",
        "text": "hello",
        "audio_url": AUDIO_URL,
        "words": [],
        "summary": "A greeting.",
        "utterances": [{
            "text": "hello", "speaker": "A", "start": 0, "end": 100,
            "confidence": 1.0, "words": [],
        }],
    }

    class Handler(BaseHTTPRequestHandler):
        def reply(self, data):
            body = json.dumps(data).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            body = self.rfile.read(int(self.headers["content-length"]))
            payload = json.loads(body) if self.path == "/v2/transcript" else body
            requests.append(("POST", self.path, self.headers["authorization"], payload))
            if self.path == "/v2/upload":
                self.reply({"upload_url": AUDIO_URL})
            else:
                self.reply(dict(transcript, status="queued"))

        def do_GET(self):
            requests.append(("GET", self.path, self.headers["authorization"], None))
            self.reply(transcript)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(aai.settings, "base_url", "http://127.0.0.1:%s" % server.server_port)
    monkeypatch.setattr(aai.settings, "api_key", "global-key")
    monkeypatch.delenv("ASSEMBLYAI_API_KEY", raising=False)
    try:
        yield requests, transcript
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


@pytest.mark.parametrize("secret", [False, True])
def test_instances_keep_their_own_keys(api, secret):
    requests, _ = api
    key = Secret.from_token if secret else lambda value: value
    tenant_a = AssemblyAITranscriber(api_key=key("key-tenant-A"))
    tenant_b = AssemblyAITranscriber(api_key=key("key-tenant-B"))
    assert aai.settings.api_key == "global-key"
    for component in (tenant_a, tenant_b, tenant_a):
        assert component.run(file_path=AUDIO_URL)["transcription"][0].content == "hello"
    assert [request[2] for request in requests] == [
        "key-tenant-A", "key-tenant-A", "key-tenant-B", "key-tenant-B",
        "key-tenant-A", "key-tenant-A",
    ]
    assert aai.settings.api_key == "global-key"


def test_concurrent_instances_keep_their_own_keys(api):
    requests, _ = api
    components = [
        AssemblyAITranscriber(api_key=value)
        for value in ("key-tenant-A", "key-tenant-B")
    ]
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda component: component.run(file_path=AUDIO_URL), components))
    assert all(result["transcription"][0].content == "hello" for result in results)
    assert sorted(request[2] for request in requests) == [
        "key-tenant-A", "key-tenant-A", "key-tenant-B", "key-tenant-B",
    ]


@pytest.mark.parametrize("explicit_none", [False, True])
def test_default_secret_resolves_environment_at_run_time(api, monkeypatch, explicit_none):
    requests, _ = api
    component = AssemblyAITranscriber(api_key=None) if explicit_none else AssemblyAITranscriber()
    monkeypatch.setenv("ASSEMBLYAI_API_KEY", "first-key")
    component.run(file_path=AUDIO_URL)
    monkeypatch.setenv("ASSEMBLYAI_API_KEY", "second-key")
    component.run(file_path=AUDIO_URL)
    assert [request[2] for request in requests] == ["first-key"] * 2 + ["second-key"] * 2
    assert aai.settings.api_key == "global-key"


@pytest.mark.parametrize("secret", [
    None,
    Secret.from_env_var("MISSING_TENANT_KEY", strict=False),
])
def test_missing_secret_never_falls_back_to_global_key(api, monkeypatch, secret):
    requests, _ = api
    monkeypatch.delenv("MISSING_TENANT_KEY", raising=False)
    with pytest.raises(ValueError):
        AssemblyAITranscriber(api_key=secret).run(file_path=AUDIO_URL)
    assert requests == []


@pytest.mark.parametrize("key", ["literal-key", Secret.from_token("literal-key")])
def test_token_secrets_refuse_serialization(key):
    pipeline = Pipeline()
    pipeline.add_component("transcriber", AssemblyAITranscriber(api_key=key))
    with pytest.raises(ValueError, match="Cannot serialize token-based secret"):
        pipeline.dumps()


def test_environment_secret_round_trip(monkeypatch):
    monkeypatch.setenv("TENANT_KEY", "never-serialize-this-value")
    component = AssemblyAITranscriber(api_key=Secret.from_env_var(["TENANT_KEY", "FALLBACK_KEY"]))
    data = component.to_dict()
    assert data["init_parameters"]["api_key"] == {
        "type": "env_var", "env_vars": ["TENANT_KEY", "FALLBACK_KEY"], "strict": True,
    }
    assert "never-serialize-this-value" not in json.dumps(data)
    restored = AssemblyAITranscriber.from_dict(data)
    assert restored.api_key.resolve_value() == "never-serialize-this-value"


def test_legacy_null_configuration_uses_environment(api, monkeypatch):
    requests, _ = api
    monkeypatch.setenv("ASSEMBLYAI_API_KEY", "reloaded-key")
    component = AssemblyAITranscriber.from_dict({
        "type": "assemblyai_haystack.transcriber.AssemblyAITranscriber",
        "init_parameters": {"api_key": None},
    })
    component.run(file_path=AUDIO_URL)
    assert [request[2] for request in requests] == ["reloaded-key"] * 2


@pytest.mark.parametrize("custom_secret", [False, True])
def test_pipeline_reload_in_fresh_process(api, tmp_path, custom_secret):
    requests, _ = api
    pipeline = Pipeline()
    secret = Secret.from_env_var("TENANT_KEY") if custom_secret else None
    pipeline.add_component("transcriber", AssemblyAITranscriber(api_key=secret))
    serialized = tmp_path / "pipeline.yml"
    serialized.write_text(pipeline.dumps())
    code = """
import inspect
import sys
from pathlib import Path
import assemblyai as aai
from haystack import Pipeline
from assemblyai_haystack import AssemblyAITranscriber
aai.settings.base_url = sys.argv[2]
aai.settings.api_key = 'unrelated-global-key'
kwargs = {}
if 'allowed_modules' in inspect.signature(Pipeline.loads).parameters:
    kwargs['allowed_modules'] = ['assemblyai_haystack.transcriber']
pipeline = Pipeline.loads(Path(sys.argv[1]).read_text(), **kwargs)
result = pipeline.run({'transcriber': {'file_path': sys.argv[3]}})
assert result['transcriber']['transcription'][0].content == 'hello'
assert aai.settings.api_key == 'unrelated-global-key'
print('Fresh-process pipeline reload authenticated with its environment secret')
"""
    env = dict(os.environ, HAYSTACK_TELEMETRY_ENABLED="false")
    env.pop("ASSEMBLYAI_API_KEY", None)
    env["TENANT_KEY" if custom_secret else "ASSEMBLYAI_API_KEY"] = "fresh-process-key"
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    result = subprocess.run(
        [sys.executable, "-c", code, str(serialized), aai.settings.base_url, AUDIO_URL],
        env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert [request[2] for request in requests] == ["fresh-process-key"] * 2
    assert "fresh-process-key" not in serialized.read_text()


@pytest.mark.parametrize("summarization,speaker_labels", [
    (False, False), (True, False), (False, True), (True, True),
])
def test_document_outputs_and_options(api, summarization, speaker_labels):
    requests, _ = api
    result = AssemblyAITranscriber(api_key="own-key").run(
        file_path=AUDIO_URL, summarization=summarization, speaker_labels=speaker_labels,
    )
    assert result["transcription"][0].content == "hello"
    assert result["transcription"][0].meta == {"transcript_id": "tid-1", "audio_url": AUDIO_URL}
    assert ("summarization" in result) == summarization
    assert ("speaker_labels" in result) == speaker_labels
    if summarization:
        assert result["summarization"][0].content == "A greeting."
    if speaker_labels:
        assert result["speaker_labels"][0].meta == {"speaker": "A"}
    assert requests[0][3].get("summarization", False) == summarization
    assert requests[0][3].get("speaker_labels", False) == speaker_labels


def test_local_file_upload_uses_instance_key(api, tmp_path):
    requests, _ = api
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"fake audio for a local mock")
    AssemblyAITranscriber(api_key="upload-key").run(file_path=str(audio))
    assert [request[1] for request in requests] == [
        "/v2/upload", "/v2/transcript", "/v2/transcript/tid-1",
    ]
    assert [request[2] for request in requests] == ["upload-key"] * 3


def test_transcription_errors_remain_visible(api):
    _, transcript = api
    transcript.update(status="error", error="mock transcription failure")
    with pytest.raises(ValueError, match="Could not transcribe file: mock transcription failure"):
        AssemblyAITranscriber(api_key="own-key").run(file_path=AUDIO_URL)
