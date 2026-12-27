"""MIDI演奏语音条插件：搜索MIDI谱 → 合成渲染OGG → 直发语音条。

两入口：
  A. LLM 工具 midi_play_send（自然语言，默认开）
     —— 工具内只做"搜谱+下载MIDI"（1~3s），渲染放后台任务（可并行）；
        完成后直发语音条 + publish_notice 触发 LLM 完成回复（消息合并进会话）。
  B. 命令词钩子（/弹奏 /弹琴，默认关，白名单仅命令式；命令路径不唤醒 LLM）

对齐 bili_audio_sender：BaseTool 动态注入、白名单仅命令式、工具内直发、
超时容忍、错误可读化、cache_dir + 自动清理；并发闸对齐 video 插件分析任务
（每会话/全局上限 + 排队超时 + 看门狗）；发送按会话串行、渲染并行。
"""
import asyncio
import hashlib
import os
import re
import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

try:
    from . import midi_src, midi_synth
    from .sent_ledger import SentLedger
except ImportError:  # 独立运行 / 非包方式加载时回退
    import midi_src  # type: ignore
    import midi_synth  # type: ignore
    from sent_ledger import SentLedger  # type: ignore

from core.plugin import BasePlugin, on, Priority
from core.logging_manager import get_logger
from core.utils.tool_utils import BaseTool
from core.provider import LLMRequest
from core.chat import MessageChain
from core.chat.message_utils import KiraMessageEvent, KiraMessageBatchEvent
from core.chat.message_elements import Text, Record, File
from core.utils.path_utils import get_data_path

logger = get_logger("midi_play_sender", "green")

_BV_ID_RE = re.compile(r"BV[0-9A-Za-z]{10}")


@dataclass
class SendResult:
    """发送/受理结果（用户文案与 LLM 文案分开，命令路径不再泄漏 LLM 指令）。"""
    ok: bool = False
    title: str = ""
    preset: str = ""
    path: str = ""
    rel: str = ""
    err: str = ""
    llm_text: str = ""
    user_text: str = ""


@dataclass
class MidiTask:
    task_id: str
    sid: str
    song: str
    preset: str
    mid: Path
    slug: str
    duration: float
    trigger: str = "tool"
    notify_llm: bool = True
    state: str = "queued"            # queued | running | done | failed | rejected | cancelled
    reserved: bool = False
    error: str = ""
    ogg_path: Path | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float = 0.0
    finished_at: float = 0.0
    asyncio_task: asyncio.Task | None = None
    queue_timer: asyncio.Task | None = None


class MidiPlayTool(BaseTool):
    name = "midi_play_send"
    description = (
        "搜索MIDI谱并用合成器演奏，发QQ语音条。用户要求弹奏/MIDI演奏/来首钢琴版/八位版等时调用。"
        "song为曲名，建议用英文名或中英混合（如 Canon in D，纯中文可能搜不到谱）；"
        "preset可选乐器(piano/guitar/nylon/organ/8bit/square/strings/bell/flute/default)；"
        "url可选（任意谱子页面/直链/MIDI文件直链/本地路径，或从搜索结果指定，优先于搜索）。"
        "渲染需数秒到数十秒，工具先返回，完成后系统会通知你并自动发送语音条（同会话可并行多首，超出排队）。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "song": {"type": "string", "description": "曲名（必填）"},
            "preset": {"type": "string", "description": "乐器preset（可选）"},
            "url": {"type": "string", "description": "已知谱子页面URL（可选，优先于搜索）"},
        },
    }

    def __init__(self, ctx, plugin):
        self.ctx = ctx
        self.plugin = plugin

    async def execute(self, event, song: str = "", preset: str = "", url: str = "",
                      *args, **kwargs) -> str:
        if str(getattr(event.adapter, "platform", "") or "").strip().lower() != "qq":
            return "当前会话不是QQ，无法发送语音条"
        try:
            res = await self.plugin._handle_request(event, song or "", preset or "", url or "")
            if isinstance(res, str):
                return res
            return res.llm_text or res.err or "处理失败"
        except midi_src.MidiSrcError as e:
            return str(e)
        except midi_synth.MidiRenderError as e:
            return str(e)
        except Exception as e:
            logger.exception("[midi_play_sender] tool failed")
            # 部分异常 str 为空（如 httpx.ConnectError）：用异常类名兜底，避免"处理失败："空消息
            msg = str(e).strip() or type(e).__name__
            return f"处理失败：{msg}"


class MidiPlaySenderPlugin(BasePlugin):
    def __init__(self, ctx, cfg: dict):
        super().__init__(ctx, cfg)
        # 默认值与 schema.json 保持一致
        self.enabled = True
        self.enable_tool = True
        self.enable_command = False
        self.command_words = ["/弹奏", "/弹琴"]
        self.default_preset = "piano"
        self.search_count = 5
        self.auto_pick_top = False
        self.max_render_seconds = 600
        self.timeout = 60
        self.score_dir_str = "files/midi_lib"
        self.cache_dir_str = "files/midi_cache"
        self.keep_midi = True
        self.copy_import_scores = True
        self.max_cache_files = 50
        self.cleanup_count = 20
        self.max_parallel_per_session = 3
        self.max_parallel_global = 4
        self.queue_timeout_sec = 600
        self.allowed_users: list[str] = []
        self.allowed_groups: list[str] = []
        self.permission_denied_message = "❌ 权限不足：你不在本功能白名单内"
        self.files_dir: Path | None = None   # 渲染缓存（OGG）
        self.scores_dir: Path | None = None  # 谱库（MIDI，默认不清理）
        # 运行状态（initialize 里重建；测试用 __new__ 构造时按 getattr 防御）
        self._tasks: dict[str, MidiTask] = {}
        self._session_counts: dict[str, int] = {}
        self._global_running = 0
        self._slot_events: dict[str, asyncio.Event] = {}
        self._send_locks: dict[str, asyncio.Lock] = {}
        self._render_locks: dict[tuple, asyncio.Lock] = {}
        self._bg_tasks: set[asyncio.Task] = set()
        self._active_paths: set[str] = set()
        self._ledger = None
        self._ledger_save_task: asyncio.Task | None = None

    async def initialize(self):
        sec = self.plugin_cfg.get("section_basic", {})
        self.enabled = sec.get("enabled", True)
        self.enable_tool = sec.get("enable_tool", True)
        self.enable_command = sec.get("enable_command", False)
        self.command_words = [str(w).strip() for w in sec.get("command_words", ["/弹奏", "/弹琴"])
                              if str(w).strip()]
        self.default_preset = sec.get("default_preset", "piano") or "piano"
        if self.default_preset not in midi_synth.PRESETS:
            self.default_preset = "piano"

        perm = self.plugin_cfg.get("section_permission", {})
        self.allowed_users = [str(u).strip() for u in perm.get("allowed_users", []) if str(u).strip()]
        self.allowed_groups = [str(g).strip() for g in perm.get("allowed_groups", []) if str(g).strip()]
        self.permission_denied_message = perm.get(
            "permission_denied_message", "❌ 权限不足：你不在本功能白名单内")

        s = self.plugin_cfg.get("section_search", {})
        self.search_count = max(1, int(s.get("search_count", 5) or 5))
        self.auto_pick_top = s.get("auto_pick_top", False)

        r = self.plugin_cfg.get("section_render", {})
        self.max_render_seconds = max(0, int(r.get("max_render_seconds", 600) or 600))
        self.timeout = max(5, int(r.get("timeout", 60) or 60))
        self.max_parallel_per_session = max(
            1, min(10, int(r.get("max_parallel_per_session", 3) or 3)))
        self.max_parallel_global = max(
            1, min(16, int(r.get("max_parallel_global", 4) or 4)))
        self.queue_timeout_sec = max(0, int(r.get("queue_timeout_sec", 600) or 0))

        c = self.plugin_cfg.get("section_cache", {})
        self.score_dir_str = c.get("score_dir", "files/midi_lib") or "files/midi_lib"
        self.cache_dir_str = c.get("cache_dir", "files/midi_cache") or "files/midi_cache"
        self.keep_midi = c.get("keep_midi", True)
        self.copy_import_scores = c.get("copy_import_scores", True)
        self.max_cache_files = max(1, int(c.get("max_cache_files", 50) or 50))
        self.cleanup_count = max(1, int(c.get("cleanup_count", 20) or 20))

        # 谱库与渲染缓存分离：谱库默认永久保留，渲染缓存按上限自动清理
        self.scores_dir = self._safe_dir(self.score_dir_str, "files/midi_lib")
        self.scores_dir.mkdir(parents=True, exist_ok=True)
        self.files_dir = self._safe_dir(self.cache_dir_str, "files/midi_cache")
        self.files_dir.mkdir(parents=True, exist_ok=True)
        self._tasks = {}
        self._session_counts = {}
        self._global_running = 0
        self._slot_events = {}
        self._send_locks = {}
        self._render_locks = {}
        self._bg_tasks = set()
        self._active_paths = set()
        self._ledger = SentLedger(self._plugin_data_dir(), logger=logger)
        self._ledger_save_task = None
        self._purge_bad_scores()
        self._cleanup_cache()
        logger.info(
            f"[midi_play_sender] ready | tool={'on' if self.enable_tool else 'off'} "
            f"cmd={'on' if self.enable_command else 'off'} preset={self.default_preset} "
            f"max_render={self.max_render_seconds}s keep_midi={'on' if self.keep_midi else 'off'} "
            f"parallel={self.max_parallel_per_session}/会话 {self.max_parallel_global}/全局 "
            f"lib={self.score_dir_str} cache={self.cache_dir_str}")

    @staticmethod
    def _safe_dir(raw: str, default: str) -> Path:
        """目录必须落在 data/ 内（防止绝对路径 / `..` 让清理删到别处）。"""
        base = Path(get_data_path()).resolve()
        try:
            cand = Path(raw)
            cand = (cand if cand.is_absolute() else base / cand).resolve()
            if cand == base or base in cand.parents:
                return cand
        except Exception:
            pass
        logger.warning("[midi_play_sender] 目录越出 data/，已回落默认 %s: %s", default, raw)
        return base / default

    def _plugin_data_dir(self):
        try:
            d = self.ctx.get_plugin_data_dir()
            if d:
                return Path(d)
        except Exception:
            pass
        try:
            return Path(get_data_path()) / "plugin_data" / "midi_play_sender"
        except Exception:
            return None

    async def terminate(self):
        """取消所有后台任务（渲染/排队/通知/入库），等待收尾并落盘台账。"""
        tasks = [t for t in list(getattr(self, "_bg_tasks", set())) if not t.done()]
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._bg_tasks = set()
        save_task = getattr(self, "_ledger_save_task", None)
        if save_task is not None and not save_task.done():
            save_task.cancel()
        self._ledger_save_task = None
        led = getattr(self, "_ledger", None)
        if led is not None:
            try:
                await asyncio.to_thread(led.save_sync)
            except Exception:
                pass
        self._tasks = {}
        self._session_counts = {}
        self._global_running = 0
        self._slot_events = {}
        self._send_locks = {}
        self._render_locks = {}

    # ---------- 权限（仅命令式入口生效；LLM 工具不受白名单限制） ----------
    def _is_allowed_event(self, event) -> bool:
        if not self.allowed_users and not self.allowed_groups:
            return True
        user_id = group_id = ""
        if hasattr(event, "message"):
            msg = event.message
            if msg.sender and getattr(msg.sender, "user_id", None):
                user_id = str(msg.sender.user_id)
            if msg.group:
                group_id = str(getattr(msg.group, "group_id", ""))
        elif getattr(event, "messages", None):
            last = event.messages[-1]
            if last.sender and getattr(last.sender, "user_id", None):
                user_id = str(last.sender.user_id)
            if last.group:
                group_id = str(getattr(last.group, "group_id", ""))
        if self.allowed_users and (not user_id or user_id not in self.allowed_users):
            return False
        if self.allowed_groups and (not group_id or group_id not in self.allowed_groups):
            return False
        return True

    @staticmethod
    def _get_sid(event) -> str:
        sid = getattr(event, "sid", None)
        if sid:
            return sid
        if getattr(event, "session", None) and getattr(event.session, "sid", None):
            return event.session.sid
        last = event.messages[-1]
        adapter = event.adapter.name if event.adapter else "qq"
        if getattr(last, "group", None) and last.group:
            return f"{adapter}:gm:{last.group.group_id}"
        return f"{adapter}:dm:{last.sender.user_id}"

    # ---------- 台账 / 任务工具 ----------
    def _spawn(self, coro, name: str = ""):
        t = asyncio.create_task(coro, name=name or "midi_bg")
        self._bg_tasks.add(t)

        def _done(task, _name=name or "midi_bg"):
            self._bg_tasks.discard(task)
            if task.cancelled():
                return
            exc = task.exception()
            if exc is not None:
                logger.warning("[midi_play_sender] 后台任务异常(%s): %s", _name, exc)

        t.add_done_callback(_done)
        return t

    def _record_sent(self, sid, mid, **fields):
        led = getattr(self, "_ledger", None)
        if led is None:
            return
        try:
            led.record(sid, mid, **fields)
            self._schedule_ledger_save()
        except Exception:
            logger.exception("[midi_play_sender] 记录已发送台账失败（忽略）")

    def _schedule_ledger_save(self):
        task = getattr(self, "_ledger_save_task", None)
        if task is not None and not task.done():
            return
        try:
            self._ledger_save_task = asyncio.create_task(self._save_ledger_later())
        except Exception:
            pass

    async def _save_ledger_later(self):
        try:
            await asyncio.sleep(2.0)
            led = getattr(self, "_ledger", None)
            if led is not None:
                await asyncio.to_thread(led.save_sync)
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.warning("[midi_play_sender] 台账后台写盘失败（忽略）")

    # ---------- 缓存 ----------
    @staticmethod
    def _slug(s: str) -> str:
        raw = str(s or "").strip()
        base = re.sub(r'[\\/:*?"<>|\s]+', "_", raw).strip("_")[:40] or "midi"
        # 不同歌名可能清洗成同一 slug → 加短哈希，避免共用同一缓存/谱子文件
        digest = hashlib.md5(raw.encode("utf-8")).hexdigest()[:6]
        return f"{base}_{digest}"

    def _find_ogg(self, slug: str, preset: str) -> Path | None:
        if self.files_dir is None:
            return None
        p = self.files_dir / f"{slug}_{preset}.ogg"
        return p if p.exists() and p.stat().st_size > 0 else None

    def _find_midi(self, slug: str) -> Path:
        if self.scores_dir is None:
            return Path(f"{slug}.mid")
        return self.scores_dir / f"{slug}.mid"

    def _find_local_score(self, song: str) -> Path | None:
        """本地谱库模糊匹配：文件名（忽略空格/下划线/连字符，转小写）包含歌名即命中。

        支持用户上传的谱子：说"弹奏 Secret Base"能命中 secret_base.mid。
        命中文件做完整解析校验：轻微损坏（data byte 越界）自动修复保留，
        无法修复的坏谱自动清除并跳过（防止坏谱阻塞在线搜索回退）。
        """
        if self.scores_dir is None or not self.scores_dir.exists():
            return None

        def norm(s: str) -> str:
            return re.sub(r"[\s_\-]+", "", s.lower())

        nk = norm(song)
        if not nk:
            return None
        try:
            files = sorted(self.scores_dir.glob("*.mid"))
        except Exception:
            return None
        for f in files:
            try:
                if f.stat().st_size <= 0 or nk not in norm(f.stem):
                    continue
            except OSError:
                continue
            try:
                midi_synth.midi_duration(f)
            except midi_synth.MidiRenderError:
                # 先尝试自动修复（个别 data byte 越界的谱可救回），修复失败才清除
                tmp = f.with_suffix(".repair.mid")
                try:
                    if midi_synth.repair_midi_file(f, tmp):
                        tmp.replace(f)
                        logger.warning(f"[midi_play_sender] 谱库坏文件已自动修复: {f.name}")
                    else:
                        logger.warning(f"[midi_play_sender] 谱库坏文件，自动清除: {f}")
                        f.unlink(missing_ok=True)
                        continue
                except Exception:
                    logger.warning(f"[midi_play_sender] 谱库坏文件，自动清除: {f}")
                    f.unlink(missing_ok=True)
                    continue
            return f
        return None

    def _purge_bad_scores(self) -> None:
        """初始化时清理谱库中的非法文件（非 MThd / 空文件）。内容损坏头正确的靠匹配时强校验清除。"""
        if self.scores_dir is None or not self.scores_dir.exists():
            return
        for f in self.scores_dir.glob("*.mid"):
            try:
                if f.stat().st_size > 0 and midi_src.is_valid_midi(f):
                    continue
            except OSError:
                pass
            logger.warning(f"[midi_play_sender] 清理非法谱子: {f}")
            f.unlink(missing_ok=True)

    @staticmethod
    def _resolve_local_path(ref: str) -> Path | None:
        """解析本地 MIDI 路径引用（bot 传的本地路径）。

        支持：绝对路径（C:\\xxx\\a.mid）、data/ 相对路径（自动拼 get_data_path）、
        file:// 协议（file:///C:/xxx/a.mid）。非本地引用（http 开头）返回 None。
        """
        ref = (ref or "").strip().strip('"')
        if not ref or ref.startswith(("http://", "https://")):
            return None
        if ref.startswith("file://"):
            ref = ref[len("file://"):]  # file:///C:/x -> /C:/x
            if re.match(r"^/[A-Za-z]:", ref):
                ref = ref[1:]           # /C:/x -> C:/x
        p = Path(ref)
        if p.is_file() and p.stat().st_size > 0:
            return p
        if ref.startswith("data/"):
            p2 = Path(get_data_path()) / ref[len("data/"):]
            if p2.is_file() and p2.stat().st_size > 0:
                return p2
        return None

    def _import_local_score(self, local: Path, dst: Path) -> Path | None:
        """处理本地/外部获得的谱子：试读 → 解析失败自动修复 → 按 copy_import_scores
        复制入谱库（方便下次点歌直接命中）或直接使用原文件。

        返回实际可用的谱子路径；文件损坏且无法修复时返回 None。
        """
        try:
            midi_synth.midi_duration(local)
            usable = local
        except midi_synth.MidiRenderError:
            # 尝试自动修复（个别 data byte 越界的谱可救回）
            tmp = Path(str(local) + ".repair.mid")
            if not midi_synth.repair_midi_file(local, tmp):
                return None
            usable = tmp
            logger.warning(f"[midi_play_sender] 本地谱已自动修复: {usable.name}")
        if self.copy_import_scores or usable != local:
            try:
                shutil.copy2(usable, dst)
            except Exception:
                if usable != local:
                    usable.unlink(missing_ok=True)
                raise
            if usable != local:
                usable.unlink(missing_ok=True)  # 清理修复临时文件，不留脏
            logger.info(f"[midi_play_sender] 本地谱已入谱库: {dst.name}")
            return dst
        return usable

    def _cleanup_cache(self) -> None:
        """渲染缓存（OGG）总是按上限清理；谱库（MIDI）默认永久保留（keep_midi=true 不清理）。"""
        self._cleanup_dir(self.files_dir)
        if not self.keep_midi:
            self._cleanup_dir(self.scores_dir)

    def _cleanup_dir(self, d: Path | None) -> None:
        try:
            if d is None or not d.exists():
                return
            now = time.time()
            active = {str(Path(p).resolve()) for p in getattr(self, "_active_paths", set())}
            files = []
            for f in d.iterdir():
                if not f.is_file():
                    continue
                try:
                    if str(f.resolve()) in active:
                        continue
                    if now - f.stat().st_mtime < 120:
                        continue
                except Exception:
                    continue
                files.append(f)
            if len(files) <= self.max_cache_files:
                return
            files.sort(key=lambda f: f.stat().st_mtime)
            to_delete = files[:self.cleanup_count]
            deleted = 0
            for f in to_delete:
                try:
                    f.unlink()
                    deleted += 1
                except Exception:
                    logger.warning(f"[midi_play_sender] 清理旧缓存失败 {f}")
            logger.info(f"[midi_play_sender] 缓存清理：删除 {deleted} 个旧文件，剩余 {len(files) - deleted} 个")
        except Exception:
            logger.warning("[midi_play_sender] 缓存清理异常")

    # ---------- 入口 A：LLM 工具注入 ----------
    @on.llm_request(priority=Priority.HIGH)
    async def inject_tool(self, event, req: LLMRequest, *_):
        if not self.enabled or not self.enable_tool:
            return
        try:
            req.tool_set.add(MidiPlayTool(ctx=self.ctx, plugin=self))
        except Exception:
            logger.exception("[midi_play_sender] tool inject failed")

    # ---------- 入口 B：命令词钩子（非阻塞，后台执行，不唤醒 LLM） ----------
    async def _send_text(self, sid: str, text: str):
        try:
            async with self._send_lock(sid):
                await self.ctx.send_message_chain(sid, MessageChain([Text(str(text))]))
        except Exception:
            logger.warning("[midi_play_sender] 发送文本失败")

    @on.im_message(priority=Priority.HIGH)
    async def handle_command(self, event: KiraMessageEvent, *_):
        if (not self.enabled or not self.enable_command
                or str(getattr(event.adapter, "platform", "") or "").strip().lower() != "qq"):
            return
        text = "".join(e.text for e in event.message.chain if isinstance(e, Text)).strip()
        if not text:
            return
        if not any(text == c or text.startswith(c + " ") for c in self.command_words):
            return
        sid = event.session.sid
        if not self._is_allowed_event(event):
            # 钩子里不等待网络发送：先出队，再后台发拒绝提示
            event.discard(force=True)
            event.stop()
            self._spawn(self._send_text(sid, self.permission_denied_message), name="midi_deny")
            return
        args = text.split(maxsplit=1)
        target = args[1].strip() if len(args) > 1 else ""
        # 命令不需要进 LLM：先让事件出队，再后台搜索/下载/渲染，避免阻塞消息总线
        event.discard(force=True)
        event.stop()
        self._spawn(self._command_do(event, sid, target), name="midi_cmd")

    async def _command_do(self, event, sid: str, target: str):
        try:
            res = await self._handle_request(event, target, "", "", trigger="command")
        except midi_src.MidiSrcError as e:
            res = SendResult(ok=False, err=str(e), llm_text=str(e), user_text=f"弹奏失败：{e}")
        except midi_synth.MidiRenderError as e:
            res = SendResult(ok=False, err=str(e), llm_text=str(e), user_text=f"弹奏失败：{e}")
        except Exception as e:
            logger.exception("[midi_play_sender] command failed")
            res = SendResult(ok=False, err=str(e), llm_text=str(e), user_text=f"弹奏失败：{e}")
        if isinstance(res, str):
            res = SendResult(ok=False, llm_text=res, user_text=res)
        # 命令路径只发用户向文案（不含 LLM 指令/内部路径）
        await self._send_text(sid, res.user_text or res.llm_text or res.err or "弹奏失败")

    # ---------- 入口 C：LLM 唤醒时顺便入库用户发的 MIDI 文件 ----------
    @on.llm_request(priority=Priority.HIGH)
    async def import_midi_on_llm(self, event, req: LLMRequest, *_):
        """LLM 被唤醒（消息进入对话处理）且消息链含 .mid/.midi 文件 → 后台静默入库。

        设计原则：文件入库只在 LLM 确实处理这条消息时发生——消息没唤醒 LLM
        （bot 没被 @ / 闲聊）就不在后台偷跑，避免不可预期的静默行为与存储占用。
        后台任务不阻塞 LLM 请求；入库静默（记日志），LLM 正在回复用户，无需插件确认。
        """
        if not self.enabled:
            return
        try:
            files = []
            for m in getattr(event, "messages", None) or []:
                for e in getattr(m, "chain", None) or []:
                    if (isinstance(e, File)
                            and str(getattr(e, "name", "") or "").lower().endswith((".mid", ".midi"))):
                        files.append(e)
            if files:
                self._spawn(self._import_midi_files(files), name="midi_import")
        except Exception:
            logger.exception("[midi_play_sender] import midi files failed")

    async def _import_midi_files(self, files: list) -> None:
        """后台静默入库：有效 MIDI 存入谱库（供'弹奏 xxx'命中），
        轻微损坏（data byte 越界等）先尝试自动修复，救回则入修复版，无法修复才跳过。"""
        saved: list[str] = []
        bad: list[str] = []
        max_bytes = 2 * 1024 * 1024
        for f in files:
            tmp = None
            try:
                src = await f.to_path()
                if not src or not os.path.exists(src):
                    logger.warning(f"[midi_play_sender] 文件不可用: {getattr(f, 'name', '')}")
                    continue
                try:
                    if os.path.getsize(src) > max_bytes:
                        logger.warning(f"[midi_play_sender] MIDI 超过 2MB，未入库: {getattr(f, 'name', '')}")
                        continue
                except OSError:
                    pass
                name = str(f.name or "untitled").rsplit(".", 1)[0]
                try:
                    await asyncio.to_thread(midi_synth.midi_duration, src)
                except midi_synth.MidiRenderError:
                    # 与 _find_local_score/_import_local_score 一致：先尝试自动修复再入库
                    tmp = Path(str(src) + ".repair.mid")
                    try:
                        if not midi_synth.repair_midi_file(src, tmp):
                            bad.append(name)
                            continue
                        await asyncio.to_thread(midi_synth.midi_duration, tmp)  # 修复后必须能完整解析
                        src = tmp
                        logger.warning(f"[midi_play_sender] 收到的坏谱已自动修复: {name}")
                    except Exception:
                        bad.append(name)
                        continue
                target = self.scores_dir / f"{self._slug(name)}.mid"
                if target.exists():
                    try:
                        same = await asyncio.to_thread(
                            lambda: target.read_bytes() == Path(src).read_bytes())
                    except Exception:
                        same = False
                    if same:
                        saved.append(name)
                        continue
                    # 不覆盖已有谱子：追加序号（避免群友上传同名文件投毒替换）
                    picked = None
                    for i in range(2, 100):
                        alt = target.with_name(f"{target.stem}_{i}.mid")
                        if not alt.exists():
                            picked = alt
                            break
                    if picked is None:
                        picked = target.with_name(f"{target.stem}_{uuid.uuid4().hex[:6]}.mid")
                    target = picked
                await asyncio.to_thread(shutil.copy2, src, target)
                saved.append(name)
            except Exception:
                logger.exception("[midi_play_sender] 保存MIDI文件失败")
            finally:
                if tmp is not None:
                    try:
                        tmp.unlink(missing_ok=True)  # 清理修复临时文件，不留脏
                    except Exception:
                        pass
        if saved:
            logger.info(f"[midi_play_sender] LLM 会话中的 MIDI 谱子已静默入库: {saved}")
        if bad:
            logger.warning(f"[midi_play_sender] 非有效 MIDI 未入库: {bad}")

    # ---------- 并发控制（每会话/全局上限 + 排队；渲染并行、发送串行） ----------
    def _slot_event(self, sid: str) -> asyncio.Event:
        ev = self._slot_events.get(sid)
        if ev is None:
            ev = asyncio.Event()
            self._slot_events[sid] = ev
        return ev

    def _try_reserve(self, sid: str) -> bool:
        if self.max_parallel_global and self._global_running >= self.max_parallel_global:
            return False
        if self._session_counts.get(sid, 0) >= self.max_parallel_per_session:
            return False
        self._session_counts[sid] = self._session_counts.get(sid, 0) + 1
        self._global_running += 1
        return True

    def _release_slot(self, sid: str) -> None:
        left = self._session_counts.get(sid, 0) - 1
        if left > 0:
            self._session_counts[sid] = left
        else:
            self._session_counts.pop(sid, None)
            lock = self._send_locks.get(sid)
            if lock is not None and not lock.locked():
                self._send_locks.pop(sid, None)
        if self._global_running > 0:
            self._global_running -= 1
        for ev in list(self._slot_events.values()):
            ev.set()

    def _send_lock(self, sid: str) -> asyncio.Lock:
        lock = self._send_locks.get(sid)
        if lock is None:
            lock = asyncio.Lock()
            self._send_locks[sid] = lock
        return lock

    def _render_lock(self, slug: str, preset: str) -> asyncio.Lock:
        key = (slug, preset)
        lock = self._render_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._render_locks[key] = lock
        if len(self._render_locks) > 256:
            for k in [k for k, v in self._render_locks.items()
                      if not v.locked() and k != key][:128]:
                self._render_locks.pop(k, None)
        return lock

    def _prune_tasks(self):
        cutoff = time.time() - 1800
        for tid in [k for k, v in self._tasks.items()
                    if v.state in ("done", "failed", "rejected", "cancelled")
                    and (v.finished_at or v.created_at) < cutoff]:
            self._tasks.pop(tid, None)
        for sid in [s for s in list(self._slot_events)
                    if not self._session_counts.get(s)][:64]:
            ev = self._slot_events.get(sid)
            if ev is not None and not ev.is_set():
                self._slot_events.pop(sid, None)
        # 防极端刷点歌：任务表最多留 500 条（优先丢最早完成的）
        if len(self._tasks) > 500:
            done_ids = sorted(
                (tid for tid, t in self._tasks.items()
                 if t.state in ("done", "failed", "rejected", "cancelled")),
                key=lambda tid: self._tasks[tid].finished_at or self._tasks[tid].created_at)
            for tid in done_ids[: len(self._tasks) - 500]:
                self._tasks.pop(tid, None)

    _global_inflight_cap_min = 32
    _global_inflight_factor = 8

    def _session_inflight(self, sid: str) -> int:
        """该会话在渲染 + 排队的任务数（用于排队上限与“前面还有几首”提示）。"""
        return sum(1 for t in self._tasks.values()
                   if t.sid == sid and t.state in ("queued", "running"))

    def _total_inflight(self) -> int:
        return sum(1 for t in self._tasks.values()
                   if t.state in ("queued", "running"))

    def _submit_render(self, sid, song, preset, mid, slug, dur, *, trigger="tool") -> SendResult:
        self._prune_tasks()
        # 排队也要有上限：每会话最多 2×并行上限在途（运行+排队），防止刷点歌无限堆积
        inflight = self._session_inflight(sid)
        cap = max(1, self.max_parallel_per_session * 2)
        if inflight >= cap:
            msg = (f"本会话已有 {inflight} 首在渲染/排队（上限 {cap}），"
                   "请等完成后再点")
            return SendResult(ok=False, err=msg, llm_text=msg, user_text=msg)
        total = self._total_inflight()
        gcap = max(self._global_inflight_cap_min,
                   self.max_parallel_global * self._global_inflight_factor)
        if total >= gcap:
            msg = f"当前全站排队任务较多（{total}，上限 {gcap}），请稍后再点"
            return SendResult(ok=False, err=msg, llm_text=msg, user_text=msg)
        task = MidiTask(task_id=uuid.uuid4().hex, sid=sid, song=song, preset=preset,
                        mid=Path(mid), slug=slug, duration=dur, trigger=trigger,
                        notify_llm=(trigger != "command"))
        self._tasks[task.task_id] = task
        if self._try_reserve(sid):
            task.state = "running"
            task.reserved = True
            task.started_at = time.time()
        else:
            task.state = "queued"
            task.reserved = False
            if self.queue_timeout_sec > 0:
                task.queue_timer = self._spawn(self._queue_watchdog(task),
                                               name=f"midi_q_{task.task_id[:8]}")
        task.asyncio_task = self._spawn(self._run_task(task),
                                        name=f"midi_r_{task.task_id[:8]}")
        if task.state == "queued":
            ahead = max(1, inflight)   # 含正在渲染与前面排队的
            ack = (f"已找到谱子《{song}》，已排队（前面还有 {ahead} 首），"
                   "轮到后自动合成并发送")
            return SendResult(ok=True, title=song, preset=preset, llm_text=ack, user_text=ack)
        ack = (f"已找到谱子《{song}》，正在合成{preset}演奏版"
               f"（约{self._est_seconds(dur)}秒），完成后自动发送")
        return SendResult(ok=True, title=song, preset=preset, llm_text=ack, user_text=ack)

    async def _queue_watchdog(self, task: MidiTask):
        try:
            await asyncio.sleep(self.queue_timeout_sec)
        except asyncio.CancelledError:
            return
        if task.state != "queued":
            return
        task.state = "rejected"
        task.error = (f"本会话已有 {self.max_parallel_per_session} 首在渲染/排队，"
                      f"排队等待超过 {self.queue_timeout_sec} 秒仍未轮到")
        task.finished_at = time.time()
        if task.asyncio_task and not task.asyncio_task.done():
            task.asyncio_task.cancel()
        await self._notify_task_failure(task, task.error)

    async def _run_task(self, task: MidiTask):
        try:
            if not task.reserved:
                while task.state == "queued":
                    ev = self._slot_event(task.sid)
                    ev.clear()
                    try:
                        await asyncio.wait_for(ev.wait(), timeout=0.5)
                    except asyncio.TimeoutError:
                        pass
                    if task.state != "queued":
                        return
                    if self._try_reserve(task.sid):
                        task.reserved = True
                        break
                if task.state != "queued" or not task.reserved:
                    return
                task.state = "running"
                task.started_at = time.time()

            ogg = await self._render_to_ogg(task)
            task.ogg_path = ogg
            await self._send_voice(task, ogg)
            task.state = "done"
            if task.notify_llm:
                self._spawn_notice(task.sid, self._success_notice(task, ogg))
        except asyncio.CancelledError:
            if task.state not in ("rejected", "failed", "done"):
                task.state = "cancelled"
                task.error = task.error or "任务已取消（插件重载或服务关闭）"
            raise
        except Exception as e:
            task.state = "failed"
            task.error = (str(e).strip() or type(e).__name__)[:200]
            logger.warning("[midi_play_sender] 渲染/发送失败《%s》: %s", task.song, task.error)
            await self._notify_task_failure(task, task.error)
        finally:
            if task.state == "running":
                task.state = "failed"
                task.error = task.error or "任务未正常结束"
            if task.reserved:
                self._release_slot(task.sid)
                task.reserved = False
            if task.queue_timer and not task.queue_timer.done():
                task.queue_timer.cancel()
            task.finished_at = task.finished_at or time.time()

    async def _render_to_ogg(self, task: MidiTask) -> Path:
        """渲染（同曲同 preset 串行；进锁后复查缓存；写临时文件再原子替换）。"""
        async with self._render_lock(task.slug, task.preset):
            cached = self._find_ogg(task.slug, task.preset)
            if cached:
                return cached
            ogg = self.files_dir / f"{task.slug}_{task.preset}.ogg"
            tmp = ogg.with_name(f"{ogg.name}.tmp.{os.getpid()}.{task.task_id[:6]}")
            try:
                await asyncio.to_thread(midi_synth.render, str(task.mid), str(tmp), task.preset)
                os.replace(tmp, ogg)
                return ogg
            except BaseException:
                try:
                    tmp.unlink(missing_ok=True)
                except Exception:
                    pass
                raise

    async def _send_voice(self, task: MidiTask, ogg: Path) -> None:
        chain = MessageChain([Record(record=str(ogg), name=Path(ogg).name)])
        active = str(Path(ogg).resolve())
        self._active_paths.add(active)
        try:
            async with self._send_lock(task.sid):
                result = await self.ctx.send_message_chain(task.sid, chain)
        finally:
            self._active_paths.discard(active)
        err = str(result.err or "") if not result.ok else ""
        if not result.ok and "超时" not in err:
            raise RuntimeError(f"发送失败：{err}")
        if not result.ok:
            logger.warning(f"[midi_play_sender] send timeout but may have delivered: {err}")
        self._record_sent(task.sid, getattr(result, "message_id", None),
                          kind="voice", title=task.song, preset=task.preset,
                          name=Path(ogg).name, trigger=task.trigger, source=task.song)

    # ---------- 完成通知（5 次快速重试 + 60s 低频重试最多 30 分钟） ----------
    _notice_retry_delays = (5, 10, 20, 40, 60)
    _notice_retry_window = 1800

    def _success_notice(self, task: MidiTask, ogg: Path) -> str:
        return (
            f"系统通知：MIDI 演奏《{task.song}》{task.preset} 版语音条已由插件自动渲染并发送到当前会话；"
            "请用一两句话告知用户演奏完成，不要重复发送语音条。"
            f"音频文件：{self._data_rel(Path(ogg))}；谱子文件：{self._data_rel(task.mid)}")

    def _failure_notice(self, task: MidiTask, reason: str) -> str:
        return (f"系统通知：MIDI 演奏失败：《{task.song}》{reason}。"
                "请把原因转述给用户（不要说系统通知）。")

    async def _notify_task_failure(self, task: MidiTask, reason: str):
        if task.notify_llm:
            self._spawn_notice(task.sid, self._failure_notice(task, reason))
        else:
            self._spawn(self._send_text(task.sid, f"演奏失败：《{task.song}》{reason}"),
                        name="midi_fail_text")

    def _spawn_notice(self, sid: str, text: str):
        self._spawn(self._publish_notice_retry(sid, text), name="midi_notice")

    async def _publish_notice_retry(self, sid: str, text: str):
        delays = self._notice_retry_delays
        window = self._notice_retry_window
        attempt = 0
        start = time.time()
        while True:
            try:
                await self.ctx.publish_notice(sid, MessageChain([Text(text)]), is_mentioned=True)
                return
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("[midi_play_sender] publish_notice failed")
            if attempt < len(delays):
                delay = delays[attempt]
                attempt += 1
            elif time.time() - start < window:
                delay = 60
            else:
                logger.error("[midi_play_sender] 完成通知连续失败超过 30 分钟，放弃: %s", sid)
                return
            try:
                await asyncio.sleep(delay)
            except asyncio.CancelledError:
                return

    # ---------- 核心处理 ----------
    async def _handle_request(self, event, song: str, preset: str, url: str, *,
                              trigger: str = "tool") -> SendResult:
        sid = self._get_sid(event)
        song = (song or "").strip()
        url = (url or "").strip()
        if not song and not url:
            msg = "请提供曲名（如：弹一首 未闻花名）"
            return SendResult(ok=False, err=msg, llm_text=msg, user_text=msg)
        preset = (preset or "").strip() or self.default_preset
        if preset not in midi_synth.PRESETS:
            preset = self.default_preset
        slug = self._slug(song or url)

        # 1) OGG 缓存命中 → 同步直发
        cached_ogg = self._find_ogg(slug, preset)
        if cached_ogg:
            return await self._send_ogg(sid, cached_ogg, song or url, preset, trigger=trigger)

        # 本地谱库优先（用户上传/历史下载的谱，文件名模糊匹配）
        mid = await asyncio.to_thread(self._find_local_score, song) or self._find_midi(slug)

        # 2) 无 MIDI 缓存 → 搜索/下载（工具/命令入口；网络请求带超时）
        if not (mid.exists() and mid.stat().st_size > 0):
            if url:
                if url.startswith(("http://", "https://")):
                    try:
                        await midi_src.download(url, mid, timeout=self.timeout)
                    except midi_src.MidiSrcError as e:
                        if not song:
                            msg = f"谱子下载失败：{e}"
                            return SendResult(ok=False, err=msg, llm_text=msg, user_text=msg)
                        logger.warning(f"[midi_play_sender] url 失效({e})，回退搜索「{song}」")
                        ok, err = await midi_src.search_and_download(
                            song, mid, self.search_count, timeout=self.timeout)
                        if not ok:
                            msg = f"谱子下载失败：{err}"
                            return SendResult(ok=False, err=msg, llm_text=msg, user_text=msg)
                else:
                    # 本地引用（绝对路径 / data/ 相对 / file://）
                    local = self._resolve_local_path(url)
                    if local is not None:
                        imported = await asyncio.to_thread(self._import_local_score, local, mid)
                        if imported is None:
                            msg = f"本地谱子不可用：{url}（文件损坏且无法自动修复）"
                            return SendResult(ok=False, err=msg, llm_text=msg, user_text=msg)
                        mid = imported
                        logger.info(f"[midi_play_sender] 使用本地谱子: {local}")
                    elif song:
                        logger.warning(f"[midi_play_sender] 本地谱不存在({url})，回退搜索「{song}」")
                        cands = await midi_src.pick_midi(song, self.search_count,
                                                         timeout=self.timeout)
                        if not cands:
                            msg = f"本地谱不存在，且在线也没找到「{song}」，试试英文名（如 Canon in D）"
                            return SendResult(ok=False, err=msg, llm_text=msg, user_text=msg)
                        if self.auto_pick_top:
                            ok, err = await midi_src.search_and_download(
                                song, mid, self.search_count, timeout=self.timeout)
                            if not ok:
                                msg = f"谱子下载失败：{err}"
                                return SendResult(ok=False, err=msg, llm_text=msg, user_text=msg)
                        else:
                            text = self._format_candidates(song, cands)
                            return SendResult(ok=False, llm_text=text, user_text=text)
                    else:
                        msg = f"本地谱子不存在或不可用：{url}"
                        return SendResult(ok=False, err=msg, llm_text=msg, user_text=msg)
            else:
                cands = await midi_src.pick_midi(song, self.search_count, timeout=self.timeout)
                if not cands:
                    msg = f"没找到「{song}」的MIDI谱，试试英文名（如 Canon in D）或加上歌手名"
                    return SendResult(ok=False, err=msg, llm_text=msg, user_text=msg)
                if self.auto_pick_top:
                    ok, err = await midi_src.search_and_download(
                        song, mid, self.search_count, timeout=self.timeout)
                    if not ok:
                        msg = f"谱子下载失败：{err}"
                        return SendResult(ok=False, err=msg, llm_text=msg, user_text=msg)
                else:
                    text = self._format_candidates(song, cands)
                    return SendResult(ok=False, llm_text=text, user_text=text)
            if not midi_src.is_valid_midi(mid):
                mid.unlink(missing_ok=True)
                msg = "谱子下载失败或文件无效，换一个候选试试"
                return SendResult(ok=False, err=msg, llm_text=msg, user_text=msg)

        # 3) 时长检查（渲染前）
        try:
            dur = await asyncio.to_thread(midi_synth.midi_duration, mid)
        except midi_synth.MidiRenderError as e:
            msg = str(e)
            return SendResult(ok=False, err=msg, llm_text=msg, user_text=msg)
        if self.max_render_seconds and dur > self.max_render_seconds:
            msg = f"该曲谱时长 {dur:.0f}s 超过上限 {self.max_render_seconds}s，未渲染"
            return SendResult(ok=False, err=msg, llm_text=msg, user_text=msg)

        # 4) 异步渲染（可并行）：工具/命令入口立即返回，后台完成渲染+直发+通知
        return self._submit_render(sid, song or url, preset, mid, slug, dur, trigger=trigger)

    @staticmethod
    def _est_seconds(dur: float) -> int:
        est = int(dur * 0.4 + 2)  # 实测约 0.35~0.4x 实时
        return max(5, min(est, 150))

    def _format_candidates(self, song: str, cands: list[dict]) -> str:
        lines = [f"找到「{song}」的MIDI谱："]
        for i, c in enumerate(cands, 1):
            host = "bitmidi" if "bitmidi.com" in c["url"] else (
                "freemidi" if "freemidi.org" in c["url"] else (
                    "hamienet" if "hamienet.com" in c["url"] else "web"))
            lines.append(f"{i}. {c.get('title', '')}｜{host}｜{c['url']}")
        lines.append("可直接传 url 再次调用直接演奏，或展示给用户选择。")
        return "\n".join(lines)

    def _data_rel(self, p: Path) -> str:
        """返回 data/ 相对路径（pixiv 同款，方便 LLM 复用文件）。不在 data 下则原样返回。"""
        try:
            return f"data/{Path(p).resolve().relative_to(Path(get_data_path()).resolve()).as_posix()}"
        except ValueError:
            return str(p)

    async def _send_ogg(self, sid: str, ogg: Path, song: str, preset: str, *,
                        trigger: str = "tool") -> SendResult:
        chain = MessageChain([Record(record=str(ogg), name=Path(ogg).name)])
        active = str(Path(ogg).resolve())
        self._active_paths.add(active)
        try:
            async with self._send_lock(sid):
                result = await self.ctx.send_message_chain(sid, chain)
        finally:
            self._active_paths.discard(active)
        err = str(result.err or "") if not result.ok else ""
        if not result.ok and "超时" not in err:
            msg = f"发送失败：{err}"
            return SendResult(ok=False, err=msg, llm_text=msg, user_text=msg)
        if not result.ok:
            logger.warning(f"[midi_play_sender] send timeout but may have delivered: {err}")
        self._record_sent(sid, getattr(result, "message_id", None), kind="voice",
                          title=song, preset=preset, name=Path(ogg).name,
                          trigger=trigger, source=song)
        llm = (f"已直接发送《{song}》{preset}版演奏（缓存），无需再次发送，只需简单回应用户。\n"
               f"发送的文件：{self._data_rel(ogg)}")
        user = f"🎵 已发送《{song}》{preset} 版演奏"
        return SendResult(ok=True, title=song, preset=preset, path=str(ogg),
                          rel=self._data_rel(ogg), llm_text=llm, user_text=user)

    # ---------- 入口 D：用户引用已发送语音条时的说明 ----------
    @staticmethod
    def _message_prompt_pairs(event, req):
        pairs = []
        prompts = getattr(req, "user_prompt", None) or []
        prompt_idx = 0
        for msg in getattr(event, "messages", None) or []:
            while prompt_idx < len(prompts) and not (
                    getattr(prompts[prompt_idx], "name", None) == "message"
                    and getattr(prompts[prompt_idx], "source", None) == "system"):
                prompt_idx += 1
            if prompt_idx >= len(prompts):
                break
            pairs.append((msg, prompts[prompt_idx]))
            prompt_idx += 1
        return pairs

    @staticmethod
    def _quoted_kind_ok(ent: dict, reply) -> bool:
        rc = getattr(reply, "chain", None)
        if not rc:
            return True
        kinds = set()
        try:
            for ele in rc:
                name = type(ele).__name__
                if name == "Video":
                    kinds.add("video")
                elif name == "Record":
                    kinds.add("voice")
        except Exception:
            return True
        if not kinds:
            return True
        return str(ent.get("kind") or "") in kinds

    def _quoted_entry(self, sid: str, reply):
        led = getattr(self, "_ledger", None)
        if led is None:
            return None
        mid = str(getattr(reply, "message_id", "") or "")
        adapter_prefix = str(sid or "").split(":", 1)[0]
        ent = led.lookup(sid, mid, adapter_prefix=adapter_prefix) if mid else None
        if ent is not None:
            return ent
        rc = getattr(reply, "chain", None)
        if not rc:
            return None
        bvid = ""
        name = ""
        try:
            for ele in rc:
                if type(ele).__name__ not in ("Video", "Record"):
                    continue
                for key in ("name", "file"):
                    v = getattr(ele, key, None)
                    if not isinstance(v, str) or not v or len(v) > 512:
                        continue
                    if v.startswith("data:") or v.startswith("base64://"):
                        continue
                    m = _BV_ID_RE.search(v)
                    if m and not bvid:
                        bvid = m.group(0)
                    if key == "name" and not name:
                        name = v
        except Exception:
            pass
        if bvid or name:
            return led.lookup(sid, "", adapter_prefix=adapter_prefix, bvid=bvid, name=name)
        return None

    @staticmethod
    def _quote_note(ent: dict) -> str:
        title = str(ent.get("title") or "")
        preset = str(ent.get("preset") or "")
        if title:
            label = f"《{title}》" + (f"{preset} 版" if preset else "")
        else:
            label = f"{preset} 版" if preset else ""
        if label:
            return f"[系统提示：被引用的语音条{label}是插件此前按用户点歌自动渲染并发送的]"
        return "[系统提示：被引用的语音条是插件此前按用户点歌自动渲染并发送的]"

    @on.llm_request(priority=Priority.LOW - 5)
    async def inject_quoted_note(self, event: KiraMessageBatchEvent, req: LLMRequest, *_):
        """用户引用 bot 已发送的语音条时，在当轮消息末尾补说明（不唤醒新回合）。"""
        if not self.enabled:
            return
        if getattr(self, "_ledger", None) is None:
            return
        sid = getattr(event.session, "sid", None) or ""
        if not sid:
            return
        try:
            pairs = self._message_prompt_pairs(event, req)
        except Exception:
            return
        for msg, p in pairs:
            if not isinstance(getattr(p, "content", None), str):
                continue
            try:
                chain = list(getattr(msg, "chain", None) or [])
            except Exception:
                continue
            for ele in chain:
                if type(ele).__name__ != "Reply":
                    continue
                try:
                    ent = self._quoted_entry(sid, ele)
                    if ent is None or not self._quoted_kind_ok(ent, ele):
                        continue
                    note = self._quote_note(ent)
                except Exception:
                    continue
                if not note:
                    continue
                target = p
                mid = str(getattr(ele, "message_id", "") or "")
                if mid and f"[Reply ID: {mid}" not in p.content:
                    for _, pp in pairs:
                        if isinstance(getattr(pp, "content", None), str) and \
                                f"[Reply ID: {mid}" in pp.content:
                            target = pp
                            break
                if note in (target.content or ""):
                    continue
                target.content = (target.content or "") + "\n" + note
