from sft.upload import upload_checkpoint


class FakeApi:
    def __init__(self):
        self.calls = []

    def create_repo(self, repo_id, **kwargs):
        self.calls.append(("create_repo", repo_id, kwargs))

    def create_branch(self, repo_id, **kwargs):
        self.calls.append(("create_branch", repo_id, kwargs))

    def upload_folder(self, **kwargs):
        self.calls.append(("upload_folder", kwargs["repo_id"], kwargs))


def test_upload_checkpoint_puts_each_step_on_its_own_branch(tmp_path):
    api = FakeApi()
    branch = upload_checkpoint(api, tmp_path, "xzAscC/postdyn-test", step=7, private=True)
    assert branch == "step7"
    names = [c[0] for c in api.calls]
    assert names == ["create_repo", "create_branch", "upload_folder"]
    assert api.calls[0][2]["private"] is True
    assert api.calls[1][2]["branch"] == "step7"
    upload = api.calls[2][2]
    assert upload["revision"] == "step7" and upload["folder_path"] == str(tmp_path)


def test_uploaded_steps_are_remembered(tmp_path):
    from sft.upload import mark_uploaded, uploaded_steps

    assert uploaded_steps(tmp_path) == {}
    mark_uploaded(tmp_path, 3)  # older format: step only
    mark_uploaded(tmp_path, 10, 123)
    assert uploaded_steps(tmp_path) == {3: None, 10: 123}


def test_upload_job_needs_the_formal_repo_name():
    # Only the main runs are uploaded, each to a repo named like XudongZhu/Qwen3-1.7B-Base-SFT-OnPolicy.
    import os
    import subprocess
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "train/sft/upload_osc.sh"
    env = {k: v for k, v in os.environ.items() if k != "REPO"}
    result = subprocess.run(["bash", script], env={**env, "RUN": "rlon-x"}, capture_output=True, text=True)
    assert result.returncode != 0
    assert "REPO" in result.stderr
