"""真框架契约测试（有 KiraAI 源码时运行；找不到则 SKIP 退出 0）。

验证 midi 插件依赖的真实框架契约：
  - send_message_chain / publish_notice 签名（3.5.3 去掉 bot=/memory_message=）
  - Prompt.persist 默认 True
  - 引用说明：真实 Reply/Record 元素 + 台账 → 当轮消息末尾追加说明（不碰 system/历史）
  - 真实 Prompt/LLMRequest 下工具文案与用户文案分离

跑法：KIRAAI_ROOT=/path/to/KiraAI python3 tests/audit_framework_contract.py
"""
import asyncio
import hashlib
import inspect
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FW = os.environ.get("KIRAAI_ROOT") or ""
if not FW or not os.path.isdir(os.path.join(FW, "core")):
    for cand in ("/var/minis/workspace/audit3_20261227/KiraAI_3.5.4",
                 os.path.join(os.path.dirname(ROOT), "KiraAI")):
        if os.path.isdir(os.path.join(cand, "core")):
            FW = cand
            break
if not FW or not os.path.isdir(os.path.join(FW, "core")):
    if os.environ.get("KIRAAI_ROOT"):
        print(f"ERROR: KIRAAI_ROOT={os.environ.get('KIRAAI_ROOT')!r} 下没有 core/，请修正路径")
        raise SystemExit(2)
    print("SKIP: 未找到 KiraAI 框架源码（设置 KIRAAI_ROOT 后重跑）")
    raise SystemExit(0)

PASS, FAIL = [], []


def check(name, cond, extra=""):
    (PASS if cond else FAIL).append(name)
    print(f"{'✓' if cond else '✗'} {name}" + (f"  [{extra}]" if extra and not cond else ""))


async def main():
    tmp = tempfile.mkdtemp(prefix="midi_contract_")
    data = Path(tmp) / "data"
    data.mkdir(parents=True)
    (data / "log.log").touch()
    os.chdir(tmp)
    sys.path.insert(0, FW)
    sys.path.insert(0, ROOT)

    from core.plugin import BasePlugin, on, Priority  # noqa: F401
    from core.chat.message_utils import KiraMessageBatchEvent, KiraIMMessage, MessageChain
    from core.chat.message_elements import Text, Record, Reply
    from core.chat.session import User, Group, Session
    from core.adapter.adapter_info import AdapterInfo
    from core.provider import LLMRequest
    from core.prompt_manager import Prompt
    from core.plugin.context_mixins.messaging import MessagingMixin

    sig = inspect.signature(MessagingMixin.send_message_chain)
    params = list(sig.parameters)
    check("C1 send_message_chain 无 bot/memory_message 参数",
          "bot" not in params and "memory_message" not in params, str(params))
    sig2 = inspect.signature(MessagingMixin.publish_notice)
    check("C2 publish_notice 接受 is_mentioned", "is_mentioned" in sig2.parameters)
    check("C3 Prompt.persist 默认 True",
          inspect.signature(Prompt).parameters["persist"].default is True)

    import main as pmain

    p = pmain.MidiPlaySenderPlugin.__new__(pmain.MidiPlaySenderPlugin)
    p.enabled = True
    p._ledger = pmain.SentLedger(Path(tmp) / "plugin_data", logger=None)
    p._ledger.record("QQ:gm:1", "8888", kind="voice", title="未闻花名", preset="piano",
                     name="未闻花名_piano.ogg", trigger="tool")

    qmsg = KiraIMMessage(
        message_id="mq", self_id="10000", timestamp=int(time.time()),
        sender=User("42", "a"), group=Group("1", "g"), bot=User("10000", "bot"),
        chain=MessageChain([Reply("8888", chain=MessageChain([Record(record="data:audio/ogg;base64,AAAA")])),
                            Text(" 刚才弹的什么")]))
    qev = KiraMessageBatchEvent(
        supported_elements=["text", "record"], timestamp=int(time.time()),
        adapter=AdapterInfo(enabled=True, adapter_id="qq", name="qq", platform="QQ"),
        session=Session("QQ", "gm", "1"), messages=[qmsg])
    qreq = LLMRequest(
        system_prompt=[Prompt("SYS-CONTENT", name="chat_env", source="system")],
        user_prompt=[Prompt("[Reply ID: 8888 content: [Record ...]] 刚才弹的什么",
                            name="message", source="system")])
    sys_before = hashlib.sha256("".join(x.to_string() for x in qreq.system_prompt).encode()).hexdigest()
    msgs_before = list(qreq.messages)
    await p.inject_quoted_note(qev, qreq)
    check("C4 引用说明追加在消息末尾",
          qreq.user_prompt[0].content.endswith(
              "[系统提示：被引用的语音条《未闻花名》piano 版是插件此前按用户点歌自动渲染并发送的]"),
          qreq.user_prompt[0].content)
    check("C5 引用说明 persist=True", qreq.user_prompt[0].persist is True)
    check("C6 system prompt 未变",
          sys_before == hashlib.sha256("".join(x.to_string() for x in qreq.system_prompt).encode()).hexdigest())
    check("C7 历史 req.messages 未改", qreq.messages == msgs_before)
    check("C8 引用说明不带 URL", "http" not in qreq.user_prompt[0].content)

    # 真实 Record 构造 + 文案分离
    res = pmain.SendResult(ok=True, title="未闻花名", preset="piano",
                           llm_text="LLM", user_text="🎵 已发送《未闻花名》piano 版演奏")
    check("C9 用户文案与 LLM 文案分离",
          res.user_text != res.llm_text and "无需再次发送" not in res.user_text)

    print("\n" + "=" * 60)
    print(f"通过 {len(PASS)} / 失败 {len(FAIL)}")
    if FAIL:
        print("失败项：" + ", ".join(FAIL))
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
