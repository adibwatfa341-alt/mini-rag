import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.engine import make_url

from helpers.config import Settings
from utils.metrics import setup_metrics

SRC = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def postgres_settings(monkeypatch):
    for name in ("USERNAME", "HOST", "MAIN_DATABASE"):
        monkeypatch.setenv(f"POSTGRES_{name}", "x")
    monkeypatch.setenv("POSTGRES_PORT", "1")
    monkeypatch.setenv("POSTGRES_PASSWORD", "p@s%40s/:#")


def test_special_characters_in_the_database_password():
    url = Settings(_env_file=None).postgres_url
    assert (url.host, url.password) == ("x", "p@s%40s/:#")
    assert make_url(url.render_as_string(hide_password=False)) == url


@pytest.mark.parametrize("password", [None, ""])
def test_flower_does_not_start_without_a_password(monkeypatch, tmp_path, password):
    monkeypatch.chdir(tmp_path)  # no .env here
    monkeypatch.delenv("CELERY_FLOWER_PASSWORD", raising=False)
    if password is not None:
        monkeypatch.setenv("CELERY_FLOWER_PASSWORD", password)
    with pytest.raises(SystemExit):
        runpy.run_path(str(SRC / "flowerconfig.py"))

    monkeypatch.setenv("CELERY_FLOWER_PASSWORD", "secret")
    assert runpy.run_path(str(SRC / "flowerconfig.py"))["basic_auth"] == ["admin:secret"]


def test_crashed_requests_are_counted():
    app = FastAPI()
    setup_metrics(app)

    @app.get("/boom/{number}")
    async def boom(number: int):
        raise RuntimeError("x")

    client = TestClient(app, raise_server_exceptions=False)
    assert client.get("/boom/1").status_code == 500
    assert 'http_requests_total{endpoint="/boom/{number}",method="GET",status="500"} 1.0' in client.get("/metrics").text


def test_metrics_add_up_all_the_worker_processes(tmp_path, monkeypatch):
    code = "from utils.metrics import REQUEST_COUNT as c; c.labels('GET', '/x', 200).inc(5)"
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path))
    for _ in range(2):
        subprocess.run([sys.executable, "-c", code], cwd=SRC, check=True)

    app = FastAPI()
    setup_metrics(app)
    text = TestClient(app).get("/metrics").text
    assert 'http_requests_total{endpoint="/x",method="GET",status="200"} 10.0' in text


def test_the_page_is_served():
    from routes.web import web_router
    app = FastAPI()
    app.include_router(web_router)
    response = TestClient(app).get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert 'id="ask"' in response.text


@pytest.mark.parametrize("workflow,process,push,expected", [
    ("PENDING", None, None, {"status": "processing"}),
    ("FAILURE", None, None, {"status": "failed", "reason": "server"}),
    ("SUCCESS", "STARTED", "PENDING", {"status": "processing"}),
    ("SUCCESS", "RETRY", "PENDING", {"status": "retrying", "reason": "server"}),
    ("SUCCESS", "FAILURE", "PENDING", {"status": "failed", "reason": "server"}),
    ("SUCCESS", "UNREADABLE", "PENDING", {"status": "failed", "reason": "unreadable"}),
    ("SUCCESS", "SUCCESS", "PENDING", {"status": "processing"}),
    ("SUCCESS", "SUCCESS", "FAILURE", {"status": "failed", "reason": "indexing"}),
    ("SUCCESS", "SUCCESS", "SUCCESS", {"status": "ready", "chunks": 4}),
])
def test_workflow_status(monkeypatch, workflow, process, push, expected):
    from celery.exceptions import CeleryError
    from routes import data

    # The error as Celery rebuilds it from the result backend: only its name is the same
    error = type("NoReadableText", (CeleryError,), {})("no text") if process == "UNREADABLE" else ValueError("x")
    process_result = {"inserted_chunks": 4} if process == "SUCCESS" else error
    process = "FAILURE" if process == "UNREADABLE" else process
    results = {
        "w": SimpleNamespace(state=workflow, result={"process_task_id": "a", "workflow_id": "b"}),
        "a": SimpleNamespace(state=process, result=process_result),
        "b": SimpleNamespace(state=push, result={}),
    }
    monkeypatch.setattr(data.celery_app, "AsyncResult", results.__getitem__)
    assert data.get_workflow_status("w") == expected


@pytest.mark.parametrize("project_id", ["0", "-5", "99999999999"])
def test_impossible_project_ids_are_refused(project_id):
    from routes import data, nlp
    app = FastAPI()
    app.include_router(data.data_router)
    app.include_router(nlp.nlp_router)
    client = TestClient(app)
    for method, path, body in [
        ("POST", "data/process/{}", {}), ("POST", "data/process-and-push/{}", {}), ("GET", "data/files/{}", None),
        ("POST", "nlp/index/push/{}", {}), ("GET", "nlp/index/info/{}", None),
        ("POST", "nlp/index/search/{}", {"text": "x"}), ("POST", "nlp/index/answer/{}", {"text": "x"}),
    ]:
        assert client.request(method, "/api/v1/" + path.format(project_id), json=body).status_code == 422
    files = {"file": ("a.txt", b"x", "text/plain")}
    assert client.post(f"/api/v1/data/upload/{project_id}", files=files).status_code == 422


def test_a_killed_worker_process_gives_its_task_back():
    from celery_app import celery_app
    import tasks.data_indexing, tasks.file_processing, tasks.process_workflow  # noqa: F401
    for name in ("tasks.file_processing.process_project_files", "tasks.data_indexing.index_data_content",
                 "tasks.process_workflow.push_after_process_task"):
        assert celery_app.tasks[name].acks_late and celery_app.tasks[name].reject_on_worker_lost


def test_only_the_web_port_is_open_to_the_network():
    import re
    compose = (SRC.parent / "docker" / "docker-compose.yml").read_text(encoding="utf-8")
    ports = re.findall(r'- "((?:[\d.]+:)?\d+:\d+)"', compose)
    assert len(ports) > 10
    assert [p for p in ports if not p.startswith("127.0.0.1:")] == ["80:80"]


def test_nginx_waits_longer_than_the_model_clients(monkeypatch):
    import re
    monkeypatch.delenv("LLM_TIMEOUT_SECONDS", raising=False)
    conf = (SRC.parent / "docker" / "nginx" / "default.conf").read_text(encoding="utf-8")
    wait = int(re.search(r"proxy_read_timeout (\d+)s", conf).group(1))
    assert wait > 2 * Settings(_env_file=None).LLM_TIMEOUT_SECONDS
