"""Harbor wrapper around the pinned Compact-Bench runner."""

import os
import shlex

from harbor.agents.base import BaseAgent


class CompactBenchAgent(BaseAgent):
    def __init__(self, *args, summarizer=None, smoke=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.summarizer = summarizer
        self.smoke = smoke is True or str(smoke).lower() == "true"

    @staticmethod
    def name():
        return "compactbench"

    def version(self):
        return "0.1.0"

    async def setup(self, environment):
        pass

    async def run(self, instruction, environment, context):
        command = ["python", "/pilot.py"]
        env = {}
        if self.smoke:
            command.append("--smoke")
        else:
            if not isinstance(self.summarizer, str) or not self.summarizer.strip():
                raise ValueError("Set --ak summarizer=MODEL or --ak smoke=true")
            command += ["--summarizer", self.summarizer]
            env = {key: os.environ[key] for key in (
                "CB_API_KEY", "CB_AGENT_MODEL", "CB_MESSAGES_URL", "CB_CHAT_URL",
                "CB_RESPONSES_URL", "CB_SUMMARIZER_API", "CB_SUMMARIZER_MAX_TOKENS",
            ) if os.environ.get(key)}
            if not all(env.get(key) for key in ("CB_API_KEY", "CB_AGENT_MODEL", "CB_MESSAGES_URL")):
                raise ValueError("Set CB_API_KEY, CB_AGENT_MODEL, and CB_MESSAGES_URL explicitly")
        result = await environment.exec(command=shlex.join(command), env=env, timeout_sec=850)
        (self.logs_dir / "compactbench.log").write_text(
            (result.stdout or "") + "\n" + (result.stderr or ""), encoding="utf-8"
        )
        if result.return_code != 0:
            raise RuntimeError("Compact-Bench failed; see agent/compactbench.log")
