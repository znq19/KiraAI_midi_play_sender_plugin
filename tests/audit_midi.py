"""MIDI 演奏语音条 v1.2.0 离线回归（不依赖 KiraAI 本体，不联网）。

覆盖：
  A. 初始化默认值 / 目录 containment / slug 哈希
  B. 缓存命中直发：用户文案 vs LLM 文案、台账记录
  C. 命令入口非阻塞（后台执行、不唤醒 LLM）
  D. 真并行渲染（同会话多首并行、发送串行）、排队、排队超时拒绝
  E. 完成通知文案 + 重试（5 次快速 + 低频）+ 命令路径不通知
  F. 引用说明：台账 → 引用消息末尾补说明（不唤醒新回合）、幂等、kind 校验、TTL、持久化
  G. 上传 MIDI 入库：不覆盖同名（追加序号）、大小上限、坏谱跳过
  H. midi_src 安全：内网地址拦截、递归深度上限；render 未知 preset 报错
  I. terminate 取消后台任务

跑法：cd <插件目录> && python3 tests/audit_midi.py
"""
import asyncio
import os
import sys
import tempfile
import time
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

PASS, FAIL = [], []


def check(name, cond, extra=""):
    (PASS if cond else FAIL).append(name)
    print(f"{'✓' if cond else '✗'} {name}" + (f"  [{extra}]" if extra and not cond else ""))


def install_stubs(data_dir):
    core = types.ModuleType("core")
    plugin = types.ModuleType("core.plugin")

    class _P:
        LOW, MEDIUM, HIGH = -50, 0, 50

    class _Reg:
        def __getattr__(self, name):
            def deco(*a, **k):
                if len(a) == 1 and callable(a[0]) and not k:
                    return a[0]
                return lambda f: f
            return deco

    plugin.BasePlugin = object
    plugin.Priority = _P
    plugin.on = _Reg()

    logmod = types.ModuleType("core.logging_manager")
    logmod.get_logger = lambda *a, **k: types.SimpleNamespace(
        info=lambda *a, **k: None, warning=lambda *a, **k: None,
        error=lambda *a, **k: None, debug=lambda *a, **k: None,
        exception=lambda *a, **k: None)

    tool_utils = types.ModuleType("core.utils.tool_utils")

    class BaseTool:
        def __init__(self, *a, ctx=None, **k):
            self.ctx = ctx

    tool_utils.BaseTool = BaseTool

    provider = types.ModuleType("core.provider")
    provider.LLMRequest = type("LLMRequest", (), {})

    chat = types.ModuleType("core.chat")
    chat.MessageChain = lambda items=None: list(items or [])
    msg_utils = types.ModuleType("core.chat.message_utils")
    msg_utils.KiraMessageEvent = type("KiraMessageEvent", (), {})
    msg_utils.KiraMessageBatchEvent = type("KiraMessageBatchEvent", (), {})
    chat.message_utils = msg_utils

    elements = types.ModuleType("core.chat.message_elements")

    class Text:
        def __init__(self, text=""):
            self.text = text

    class Record:
        def __init__(self, record=None, mime=None, name=None, transcript=None):
            self.record = record
            self.name = name

    class Reply:
        def __init__(self, message_id="", message_content=None, chain=None):
            self.message_id = str(message_id)
            self.message_content = message_content
            self.chain = chain

    class Video:
        def __init__(self, file="", name=None, size=None, mime=None):
            self.file = file
            self.name = name

    class File:
        def __init__(self, file="", name=None, **kw):
            self.file = file
            self.name = name

        async def to_path(self):
            return self.file

    elements.Text = Text
    elements.Record = Record
    elements.Reply = Reply
    elements.Video = Video
    elements.File = File
    chat.message_elements = elements

    path_utils = types.ModuleType("core.utils.path_utils")
    path_utils.get_data_path = lambda: __import__("pathlib").Path(data_dir)

    prompt_manager = types.ModuleType("core.prompt_manager")

    class Prompt:
        def __init__(self, content="", name=None, source=None, end="\n", persist=True, **kw):
            self.content, self.name, self.source = content, name, source
            self.end, self.persist = end, persist

        def to_string(self):
            return (self.content or "") + (self.end or "")

    prompt_manager.Prompt = Prompt

    sys.modules.update({
        "core": core, "core.plugin": plugin, "core.logging_manager": logmod,
        "core.utils": types.ModuleType("core.utils"),
        "core.utils.tool_utils": tool_utils, "core.provider": provider,
        "core.chat": chat, "core.chat.message_utils": msg_utils,
        "core.chat.message_elements": elements,
        "core.utils.path_utils": path_utils, "core.prompt_manager": prompt_manager,
    })
    return Text, Record, Reply, Video, File


def make_ctx(data_dir):
    sent = []
    notices = []
    publish_fail = {"n": 0}

    class Ctx:
        adapter_mgr = None

        def get_plugin_data_dir(self):
            d = __import__("pathlib").Path(data_dir) / "plugin_data"
            d.mkdir(parents=True, exist_ok=True)
            return d

        async def send_message_chain(self, sid, chain):
            sent.append((sid, chain))
            return types.SimpleNamespace(ok=True, err="", message_id="8888")

        async def publish_notice(self, sid, chain, is_mentioned=True, **kw):
            if publish_fail["n"] > 0:
                publish_fail["n"] -= 1
                raise RuntimeError("adapter unavailable")
            notices.append((sid, chain, is_mentioned))

    ctx = Ctx()
    ctx._sent = sent
    ctx._notices = notices
    ctx._publish_fail = publish_fail
    return ctx


def build_plugin(data_dir, cfg=None):
    for m in ("main", "midi_src", "midi_synth", "synth", "sent_ledger"):
        sys.modules.pop(m, None)
    import importlib
    main_mod = importlib.import_module("main")
    p = main_mod.MidiPlaySenderPlugin.__new__(main_mod.MidiPlaySenderPlugin)
    p.ctx = make_ctx(data_dir)
    p.plugin_cfg = cfg or {}
    p._bg_tasks = set()
    p._tasks = {}
    p._session_counts = {}
    p._global_running = 0
    p._slot_events = {}
    p._send_locks = {}
    p._render_locks = {}
    p._active_paths = set()
    p._ledger = None
    p._ledger_save_task = None
    return p, main_mod


def make_midi(path, note_time=480):
    import mido
    mid = mido.MidiFile()
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    track.append(mido.Message("note_on", note=60, velocity=100, time=0))
    track.append(mido.Message("note_off", note=60, velocity=0, time=note_time))
    mid.save(str(path))
    return path


def make_event(sid="QQ:gm:1", text="x", mid="m1"):
    msg = types.SimpleNamespace(
        message_id=mid, self_id="10000",
        sender=types.SimpleNamespace(user_id="42"), group=None,
        raw_message=None, is_notice=False,
        chain=[types.SimpleNamespace(text=text, type=None)])
    ev = types.SimpleNamespace(
        session=types.SimpleNamespace(sid=sid),
        adapter=types.SimpleNamespace(name="QQ", platform="QQ"),
        message=msg, raw_message=None, supported_elements=["text", "record"])
    ev.discard = lambda force=False: None
    ev.stop = lambda: None
    return ev


async def drain(p, timeout=3.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        tasks = [t for t in list(p._bg_tasks) if not t.done()]
        if not tasks:
            return
        await asyncio.gather(*tasks, return_exceptions=True)


async def t_initialize(Text, Record):
    tmp = tempfile.mkdtemp(prefix="midi_init_")
    p, mod = build_plugin(tmp)
    await p.initialize()
    check("A1 默认并行 3/4、排队 600s",
          (p.max_parallel_per_session, p.max_parallel_global, p.queue_timeout_sec) == (3, 4, 600))
    check("A2 默认 preset=piano", p.default_preset == "piano")
    data_root = mod.get_data_path().resolve()
    check("A3 目录在 data 内", str(p.files_dir).startswith(str(data_root)))
    # 越界目录回落默认
    p2, _ = build_plugin(tmp, {"section_cache": {"cache_dir": "/etc", "score_dir": "../outside"}})
    await p2.initialize()
    base = mod.get_data_path().resolve()
    check("A4 绝对/越界目录回落 data 内",
          str(p2.files_dir).startswith(str(base)) and str(p2.scores_dir).startswith(str(base)))
    # slug 冲突：清洗后相同但原文不同 → 哈希区分
    check("A5 slug 冲突加哈希", p._slug("a/b") != p._slug("a_b"), f"{p._slug('a/b')} vs {p._slug('a_b')}")
    await p.terminate()
    await p2.terminate()
    return tmp


async def t_cached_send_ledger(Text, Record):
    tmp = tempfile.mkdtemp(prefix="midi_cache_")
    p, mod = build_plugin(tmp)
    await p.initialize()
    p.ctx = make_ctx(tmp)
    song = "测试曲"
    slug = p._slug(song)
    ogg = p.files_dir / f"{slug}_piano.ogg"
    ogg.write_bytes(b"OggS" + b"\0" * 64)
    ev = make_event(sid="QQ:gm:1")
    res = await p._handle_request(ev, song, "piano", "")
    check("B1 缓存命中直发成功", res.ok and "已直接发送" in res.llm_text, str(res))
    check("B2 LLM 文案含“无需再次发送”", "无需再次发送" in res.llm_text)
    check("B3 用户文案是“🎵 已发送《…》piano 版演奏”",
          res.user_text == f"🎵 已发送《{song}》piano 版演奏", res.user_text)
    ent = p._ledger.lookup("QQ:gm:1", "8888")
    check("B4 台账记录平台 message_id", ent is not None and ent.get("kind") == "voice"
          and ent.get("title") == song and ent.get("preset") == "piano", str(ent))
    check("B5 只发一条语音", len(p.ctx._sent) == 1 and
          type(p.ctx._sent[0][1][0]).__name__ == "Record")
    await p.terminate()
    return tmp


async def t_command_nonblocking(Text, Record):
    tmp = tempfile.mkdtemp(prefix="midi_cmd_")
    p, mod = build_plugin(tmp, {"section_basic": {"enable_command": True, "command_words": ["/弹奏"]}})
    await p.initialize()
    p.ctx = make_ctx(tmp)
    p.ctx.adapter_mgr = None

    async def slow_req(event, song, preset, url, **kw):
        await asyncio.sleep(0.4)
        return mod.SendResult(ok=True, llm_text="LLM-TEXT", user_text="🎵 已发送《X》piano 版演奏")

    p._handle_request = slow_req
    # 构造含 Text 的命令事件
    ev = make_event(sid="QQ:gm:1", text="/弹奏 未闻花名")
    ev.message.chain = [Text("/弹奏 未闻花名")]
    t0 = time.time()
    await p.handle_command(ev)
    cost = (time.time() - t0) * 1000
    check("C1 命令钩子不阻塞（<50ms）", cost < 50, f"{cost:.1f}ms")
    check("C2 命令已转后台", len([t for t in p._bg_tasks if not t.done()]) == 1)
    await drain(p)
    texts = ["".join(getattr(x, "text", "") for x in chain) for _, chain in p.ctx._sent]
    check("C3 后台发出用户文案", any(t == "🎵 已发送《X》piano 版演奏" for t in texts), str(texts))
    check("C4 命令路径不唤醒 LLM（无 notice）", not p.ctx._notices, str(p.ctx._notices))
    await p.terminate()
    return tmp


async def t_parallel_queue(Text, Record):
    tmp = tempfile.mkdtemp(prefix="midi_par_")
    p, mod = build_plugin(tmp, {"section_render": {
        "max_parallel_per_session": 2, "max_parallel_global": 4, "queue_timeout_sec": 0}})
    await p.initialize()
    p.ctx = make_ctx(tmp)
    for _song in ("SongA", "SongB"):
        make_midi(p.scores_dir / f"{p._slug(_song)}.mid")
    active = {"cur": 0, "max": 0, "render_calls": 0, "send_overlap": 0, "send_cur": 0}
    import threading
    lock = threading.Lock()

    def fake_render(mid_path, out_path, preset="piano", **kw):
        with lock:
            active["cur"] += 1
            active["max"] = max(active["max"], active["cur"])
            active["render_calls"] += 1
        time.sleep(0.35)
        __import__("pathlib").Path(out_path).write_bytes(b"OggS" + b"\0" * 64)
        with lock:
            active["cur"] -= 1
        return str(out_path), 1.0

    orig_render = mod.midi_synth.render
    mod.midi_synth.render = fake_render

    orig_send = p.ctx.send_message_chain

    async def slow_send(sid, chain):
        active["send_cur"] += 1
        active["send_overlap"] = max(active["send_overlap"], active["send_cur"])
        await asyncio.sleep(0.05)
        active["send_cur"] -= 1
        return await orig_send(sid, chain)

    p.ctx.send_message_chain = slow_send
    ev = make_event(sid="QQ:gm:1")
    # 同会话两首不同歌 → 并行渲染
    r1 = await p._handle_request(ev, "SongA", "piano", "")
    r2 = await p._handle_request(ev, "SongB", "piano", "")
    check("D1 两个任务都受理", r1.ok and r2.ok)
    await drain(p, timeout=5)
    check("D2 两首真并行（同时渲染数=2）", active["max"] == 2, str(active))
    check("D3 两次渲染都完成", active["render_calls"] == 2, str(active))
    check("D4 发送串行（无重叠）", active["send_overlap"] == 1, str(active))
    check("D5 两个任务状态 done",
          all(t.state == "done" for t in p._tasks.values()),
          str([(t.song, t.state, t.error) for t in p._tasks.values()]))

    # 每会话上限 1 → 第二首排队，第一首完成后自动开始
    p2, mod2 = build_plugin(tmp, {"section_render": {
        "max_parallel_per_session": 1, "max_parallel_global": 1, "queue_timeout_sec": 0}})
    await p2.initialize()
    p2.ctx = make_ctx(tmp)
    mod2.midi_synth.render = fake_render
    for _song in ("SongC", "SongD"):
        make_midi(p2.scores_dir / f"{p2._slug(_song)}.mid")
    ev2 = make_event(sid="QQ:gm:2")
    a = await p2._handle_request(ev2, "SongC", "piano", "")
    b = await p2._handle_request(ev2, "SongD", "piano", "")
    check("D6 第二首进入排队", "已排队" in b.llm_text and "已排队" not in a.llm_text, b.llm_text)
    states = [t.state for t in p2._tasks.values()]
    check("D7 一个 running 一个 queued", sorted(states) == ["queued", "running"], str(states))
    await drain(p2, timeout=5)
    check("D8 排队任务最终都 done",
          all(t.state == "done" for t in p2._tasks.values()),
          str([(t.song, t.state, t.error) for t in p2._tasks.values()]))
    # 排队上限：每会话最多 2×并行上限在途（运行+排队），再多直接拒绝
    p3, mod3 = build_plugin(tmp, {"section_render": {
        "max_parallel_per_session": 1, "max_parallel_global": 1, "queue_timeout_sec": 0}})
    await p3.initialize()
    p3.ctx = make_ctx(tmp)

    def slow_render3(mid_path, out_path, preset="piano", **kw):
        time.sleep(0.4)
        __import__("pathlib").Path(out_path).write_bytes(b"OggS" + b"\0" * 64)
        return str(out_path), 1.0

    mod3.midi_synth.render = slow_render3
    for _song in ("CapA", "CapB", "CapC"):
        make_midi(p3.scores_dir / f"{p3._slug(_song)}.mid")
    ev3 = make_event(sid="QQ:gm:5")
    r_a = await p3._handle_request(ev3, "CapA", "piano", "")
    r_b = await p3._handle_request(ev3, "CapB", "piano", "")
    r_c = await p3._handle_request(ev3, "CapC", "piano", "")
    check("D11 排队上限生效（第 3 首被拒）",
          r_a.ok and r_b.ok and (not r_c.ok) and "上限" in r_c.llm_text, r_c.llm_text)
    await drain(p3, timeout=5)
    await p3.terminate()
    # 全站排队上限（防止多会话同时刷点歌把任务表堆爆）
    p4, mod4 = build_plugin(tmp, {"section_render": {
        "max_parallel_per_session": 3, "max_parallel_global": 1, "queue_timeout_sec": 0}})
    await p4.initialize()
    p4.ctx = make_ctx(tmp)
    p4._global_inflight_cap_min = 2
    p4._global_inflight_factor = 1
    mod4.midi_synth.render = slow_render3
    for _song in ("G1", "G2", "G3"):
        make_midi(p4.scores_dir / f"{p4._slug(_song)}.mid")
    r_g1 = await p4._handle_request(make_event(sid="QQ:gm:7"), "G1", "piano", "")
    r_g2 = await p4._handle_request(make_event(sid="QQ:gm:8"), "G2", "piano", "")
    r_g3 = await p4._handle_request(make_event(sid="QQ:gm:9"), "G3", "piano", "")
    check("D12 全站排队上限生效（跨会话第 3 首被拒）",
          r_g1.ok and r_g2.ok and (not r_g3.ok) and "全站" in r_g3.llm_text, r_g3.llm_text)
    await drain(p4, timeout=5)
    await p4.terminate()
    mod.midi_synth.render = orig_render
    await p.terminate()
    await p2.terminate()
    return tmp


async def t_queue_timeout(Text, Record):
    tmp = tempfile.mkdtemp(prefix="midi_qto_")
    p, mod = build_plugin(tmp, {"section_render": {
        "max_parallel_per_session": 1, "max_parallel_global": 1, "queue_timeout_sec": 1}})
    await p.initialize()
    p.ctx = make_ctx(tmp)

    def slow_render(mid_path, out_path, preset="piano", **kw):
        time.sleep(2.0)
        __import__("pathlib").Path(out_path).write_bytes(b"OggS" + b"\0" * 64)
        return str(out_path), 1.0

    mod.midi_synth.render = slow_render
    for _song in ("LongSong", "WaitSong"):
        make_midi(p.scores_dir / f"{p._slug(_song)}.mid")
    ev = make_event(sid="QQ:gm:3")
    await p._handle_request(ev, "LongSong", "piano", "")
    await p._handle_request(ev, "WaitSong", "piano", "")
    await asyncio.sleep(1.3)
    states = {t.song: t.state for t in p._tasks.values()}
    check("D9 排队超时被拒绝", states.get("WaitSong") == "rejected", str(states))
    await drain(p, timeout=3)
    check("D10 被拒任务发了失败通知",
          any("排队" in "".join(getattr(x, "text", "") for x in ch) for _, ch, _ in p.ctx._notices),
          str(p.ctx._notices))
    await p.terminate()
    return tmp


async def t_notice_and_retry(Text, Record):
    tmp = tempfile.mkdtemp(prefix="midi_notice_")
    p, mod = build_plugin(tmp)
    await p.initialize()
    p.ctx = make_ctx(tmp)
    song = "通知曲"
    make_midi(p.scores_dir / f"{p._slug(song)}.mid")

    def fake_render(mid_path, out_path, preset="piano", **kw):
        __import__("pathlib").Path(out_path).write_bytes(b"OggS" + b"\0" * 64)
        return str(out_path), 1.0

    mod.midi_synth.render = fake_render
    ev = make_event(sid="QQ:gm:1")
    await p._handle_request(ev, song, "piano", "")
    await drain(p)
    texts = ["".join(getattr(x, "text", "") for x in ch) for _, ch, _ in p.ctx._notices]
    check("E1 工具路径完成通知已发", len(texts) == 1, str(texts))
    note = texts[0] if texts else ""
    check("E2 通知文案事实式 + 当前会话 + 保留不要重复",
          "已由插件自动渲染并发送到当前会话" in note
          and "请用一两句话告知用户演奏完成" in note
          and "不要重复发送语音条" in note and "群里" not in note, note)

    # 重试：失败 2 次后成功（延迟设 0 加速）
    p._notice_retry_delays = (0, 0, 0, 0, 0)
    p._notice_retry_window = 0
    p.ctx._publish_fail["n"] = 2
    before = len(p.ctx._notices)
    await p._publish_notice_retry("QQ:gm:1", "RETRY-TEXT")
    check("E3 通知失败重试后成功", len(p.ctx._notices) == before + 1 and p.ctx._publish_fail["n"] == 0)
    await p.terminate()
    return tmp


async def t_quote_note(Text, Record, Reply, Video):
    tmp = tempfile.mkdtemp(prefix="midi_quote_")
    p, mod = build_plugin(tmp)
    await p.initialize()
    p.ctx = make_ctx(tmp)
    song = "未闻花名"
    ogg = p.files_dir / f"{p._slug(song)}_piano.ogg"
    ogg.write_bytes(b"OggS" + b"\0" * 64)
    await p._handle_request(make_event(sid="QQ:gm:1"), song, "piano", "")
    check("F1 缓存发送记录台账", p._ledger.lookup("QQ:gm:1", "8888") is not None)

    quoted = [Record(record="data:audio/ogg;base64,AAAA")]
    chain = [Reply("8888", chain=quoted), Text(" 刚才弹的什么？")]
    batch = types.SimpleNamespace(
        session=types.SimpleNamespace(sid="QQ:gm:1"),
        messages=[types.SimpleNamespace(message_id="mq", message_str="", chain=chain)])
    req = types.SimpleNamespace(user_prompt=[
        sys.modules["core.prompt_manager"].Prompt(
            "[Reply ID: 8888 content: [Record ...]] 刚才弹的什么？",
            name="message", source="system")])
    before_sent = len(p.ctx._sent)
    await p.inject_quoted_note(batch, req)
    content = req.user_prompt[0].content
    check("F2 引用说明追加在消息末尾",
          content.endswith("[系统提示：被引用的语音条《未闻花名》piano 版是插件此前按用户点歌自动渲染并发送的]"),
          content)
    check("F3 不额外发送/不唤醒", len(p.ctx._sent) == before_sent and not p.ctx._notices)
    check("F4 说明不带 URL", "http" not in content)
    await p.inject_quoted_note(batch, req)
    check("F5 幂等不重复", req.user_prompt[0].content.count("被引用的语音条") == 1)
    # kind 不符
    req2 = types.SimpleNamespace(user_prompt=[
        sys.modules["core.prompt_manager"].Prompt("[Reply ID: 8888 content: [Video ...]]", name="message", source="system")])
    batch2 = types.SimpleNamespace(
        session=types.SimpleNamespace(sid="QQ:gm:1"),
        messages=[types.SimpleNamespace(message_id="mq2", message_str="",
                                        chain=[Reply("8888", chain=[Video("x.mp4", name="x.mp4")])])])
    await p.inject_quoted_note(batch2, req2)
    check("F6 kind 不符不注入", "被引用的语音条" not in req2.user_prompt[0].content)
    # 持久化
    await asyncio.to_thread(p._ledger.save_sync)
    led2 = mod.SentLedger(__import__("pathlib").Path(tmp) / "plugin_data", logger=None)
    check("F7 台账持久化可重载", led2.lookup("QQ:gm:1", "8888") is not None)
    p._ledger._entries["QQ:gm:1|8888"]["ts"] = time.time() - 15 * 24 * 3600
    check("F8 超过 14 天不命中", p._ledger.lookup("QQ:gm:1", "8888") is None)
    await p.terminate()
    return tmp


async def t_import_files(Text, Record, File):
    tmp = tempfile.mkdtemp(prefix="midi_imp_")
    p, mod = build_plugin(tmp)
    await p.initialize()
    src = make_midi(__import__("pathlib").Path(tmp) / "upload.mid")
    f = File(file=str(src), name="MySong.mid")
    await p._import_midi_files([f])
    slug = p._slug("MySong")
    target = p.scores_dir / f"{slug}.mid"
    check("G1 有效 MIDI 入库", target.exists())
    # 同名不同内容 → 不覆盖，追加序号
    src2 = __import__("pathlib").Path(tmp) / "upload2.mid"
    make_midi(src2, note_time=960)
    f2 = File(file=str(src2), name="MySong.mid")
    await p._import_midi_files([f2])
    alt = p.scores_dir / f"{slug}_2.mid"
    check("G2 同名不覆盖（追加 _2）", alt.exists() and target.read_bytes() != alt.read_bytes())
    # 同内容再传 → 不新增
    before = len(list(p.scores_dir.glob("*.mid")))
    await p._import_midi_files([File(file=str(src), name="MySong.mid")])
    check("G3 同内容不重复入库", len(list(p.scores_dir.glob("*.mid"))) == before)
    # 坏文件跳过
    bad = __import__("pathlib").Path(tmp) / "bad.mid"
    bad.write_bytes(b"not a midi")
    await p._import_midi_files([File(file=str(bad), name="Bad.mid")])
    check("G4 坏文件不入库", not (p.scores_dir / f"{p._slug('Bad')}.mid").exists())
    # 超大跳过
    big = __import__("pathlib").Path(tmp) / "big.mid"
    big.write_bytes(b"MThd" + b"\0" * (2 * 1024 * 1024 + 10))
    await p._import_midi_files([File(file=str(big), name="Big.mid")])
    check("G5 超过 2MB 不入库", not (p.scores_dir / f"{p._slug('Big')}.mid").exists())
    await p.terminate()
    return tmp


async def t_src_guard(Text, Record):
    tmp = tempfile.mkdtemp(prefix="midi_src_")
    p, mod = build_plugin(tmp)
    ms = mod.midi_src
    check("H1 拦截回环/私网/元数据",
          ms._blocked_ip("127.0.0.1") and ms._blocked_ip("10.1.2.3")
          and ms._blocked_ip("192.168.1.1") and ms._blocked_ip("169.254.169.254")
          and ms._blocked_ip("::1") and ms._blocked_ip("fc00::1"))
    check("H2 放行公网 IP", not ms._blocked_ip("8.8.8.8") and not ms._blocked_ip("2606:4700:4700::1111"))
    # 请求钩子拒绝本机
    import httpx
    req = httpx.Request("GET", "http://127.0.0.1:8080/x.mid")
    raised = False
    try:
        await ms._guard_request(req)
    except ms.MidiSrcError:
        raised = True
    check("H3 _guard_request 拒绝 127.0.0.1", raised)
    # 递归深度上限
    raised = False
    try:
        await ms.direct_download("http://example.com/x", __import__("pathlib").Path(tmp) / "o.mid", _depth=3)
    except ms.MidiSrcError as e:
        raised = "层数" in str(e)
    check("H4 HTML 跳转层数上限", raised)
    # render 未知 preset 报错
    raised = False
    try:
        mod.midi_synth.render(str(__import__("pathlib").Path(tmp) / "x.mid"),
                              str(__import__("pathlib").Path(tmp) / "x.ogg"), "nope")
    except mod.midi_synth.MidiRenderError:
        raised = True
    check("H5 render 未知 preset 报错", raised)
    return tmp


async def t_terminate(Text, Record):
    tmp = tempfile.mkdtemp(prefix="midi_term_")
    p, mod = build_plugin(tmp, {"section_render": {"max_parallel_per_session": 2, "max_parallel_global": 2}})
    await p.initialize()
    p.ctx = make_ctx(tmp)

    def slow_render(mid_path, out_path, preset="piano", **kw):
        time.sleep(2.0)
        return str(out_path), 1.0

    mod.midi_synth.render = slow_render
    make_midi(p.scores_dir / f"{p._slug('TermSong')}.mid")
    ev = make_event(sid="QQ:gm:9")
    await p._handle_request(ev, "TermSong", "piano", "")
    await asyncio.sleep(0.1)
    t0 = time.time()
    await p.terminate()
    cost = time.time() - t0
    check("I1 terminate 快速取消并等待收尾", cost < 1.0, f"{cost:.2f}s")
    check("I2 任务表/并发计数清空",
          not p._tasks and not p._session_counts and p._global_running == 0)
    return tmp


async def main():
    data = tempfile.mkdtemp(prefix="midi_data_")
    Text, Record, Reply, Video, File = install_stubs(data)
    for fn in (t_initialize, t_cached_send_ledger, t_command_nonblocking,
               t_parallel_queue, t_queue_timeout, t_notice_and_retry,
               t_src_guard, t_terminate):
        await fn(Text, Record)
    await t_import_files(Text, Record, File)
    await t_quote_note(Text, Record, Reply, Video)
    print("\n" + "=" * 60)
    print(f"通过 {len(PASS)} / 失败 {len(FAIL)}")
    if FAIL:
        print("失败项：" + ", ".join(FAIL))
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
