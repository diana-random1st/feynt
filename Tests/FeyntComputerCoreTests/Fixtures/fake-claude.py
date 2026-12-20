#!/usr/bin/python3
"""A stand-in for `claude -p --input-format stream-json --output-format stream-json` used by
ClaudeSessionTests. It accepts (and ignores) every real flag, prints a system/init line, and answers
each user message with a scripted, streamed reply:

    say "<first word of the message>[ +image]"
    done

Magic words in the message text:
    SLOW     stream slowly so the test can interrupt mid-turn
    CONTROL  send a control_request first and report the host's answer ("got <subtype>")
    BIG      print a ~3 MB line before the reply
    CRASH    write to stderr and exit with status 3

A control_request "interrupt" stops the running turn (control_response success, then a result with
subtype error_during_execution and terminal_reason interrupted). The process exits on stdin EOF.
"""
import json
import os
import queue
import sys
import threading
import time
import uuid

SESSION_ID = "fake-%d" % os.getpid()


def model_from_args():
    args = sys.argv[1:]
    for i, arg in enumerate(args):
        if arg == "--model" and i + 1 < len(args):
            return args[i + 1]
    return "fake-model"


def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def stream_event(event):
    emit({"type": "stream_event", "event": event, "session_id": SESSION_ID})


inbox = queue.Queue()


def read_stdin():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            inbox.put(json.loads(line))
        except ValueError:
            sys.stderr.write("fake-claude: bad input line\n")
            sys.stderr.flush()
    inbox.put(None)


def message_text_and_image(msg):
    content = msg.get("message", {}).get("content", [])
    if isinstance(content, str):
        return content, False
    text = "".join(block.get("text", "") for block in content if block.get("type") == "text")
    has_image = any(block.get("type") == "image" for block in content)
    return text, has_image


pending = []  # messages that arrived while a turn was streaming


def next_message(block=True, timeout=None):
    if pending:
        return pending.pop(0)
    return inbox.get(block=block, timeout=timeout)


def answer_idle_control(msg):
    emit({"type": "control_response",
          "response": {"subtype": "success", "request_id": msg.get("request_id")}})


def check_interrupt():
    """Returns True if an interrupt arrived; other messages are kept for later."""
    while True:
        try:
            msg = inbox.get_nowait()
        except queue.Empty:
            return False
        if msg is None:
            pending.append(None)
            return False
        if msg.get("type") == "control_request" and msg.get("request", {}).get("subtype") == "interrupt":
            emit({"type": "control_response",
                  "response": {"subtype": "success", "request_id": msg.get("request_id")}})
            return True
        pending.append(msg)


def run_turn(text, has_image):
    words = text.split()
    first = words[0] if words else "nothing"
    started = time.time()

    if "CRASH" in text:
        sys.stderr.write("fake crash: something went wrong\n")
        sys.stderr.flush()
        os._exit(3)

    if "BIG" in text:
        emit({"type": "big_payload", "data": "x" * (3 * 1024 * 1024)})

    reply_first = first
    if "CONTROL" in text:
        emit({"type": "control_request", "request_id": "req-1",
              "request": {"subtype": "can_use_tool", "tool_name": "Bash"}})
        while True:
            msg = inbox.get()
            if msg is None:
                return
            if msg.get("type") == "control_response":
                reply_first = "got " + msg.get("response", {}).get("subtype", "?")
                break
            pending.append(msg)

    reply = 'say "%s%s"\ndone' % (reply_first, " +image" if has_image else "")
    if "SLOW" in text:
        reply = "".join('say "step %d"\n' % i for i in range(40)) + "done"

    stream_event({"type": "message_start",
                  "message": {"id": "msg_" + uuid.uuid4().hex[:8], "role": "assistant", "content": []}})
    stream_event({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
    step = 3
    for i in range(0, len(reply), step):
        if "SLOW" in text:
            time.sleep(0.02)
            if check_interrupt():
                emit({"type": "result", "subtype": "error_during_execution", "is_error": True,
                      "duration_ms": int((time.time() - started) * 1000), "session_id": SESSION_ID,
                      "terminal_reason": "interrupted", "usage": {"input_tokens": 1, "output_tokens": 1}})
                return
        stream_event({"type": "content_block_delta", "index": 0,
                      "delta": {"type": "text_delta", "text": reply[i:i + step]}})
    stream_event({"type": "content_block_stop", "index": 0})
    emit({"type": "assistant", "session_id": SESSION_ID,
          "message": {"id": "msg", "model": model_from_args(), "role": "assistant",
                      "content": [{"type": "text", "text": reply}], "stop_reason": None}})
    stream_event({"type": "message_delta", "delta": {"stop_reason": "end_turn"}})
    stream_event({"type": "message_stop"})
    emit({"type": "result", "subtype": "success", "is_error": False,
          "duration_ms": int((time.time() - started) * 1000), "duration_api_ms": 1,
          "result": reply, "session_id": SESSION_ID, "total_cost_usd": 0.0001,
          "usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 0},
          "terminal_reason": "completed"})


def main():
    threading.Thread(target=read_stdin, daemon=True).start()
    emit({"type": "system", "subtype": "init", "cwd": os.getcwd(), "session_id": SESSION_ID,
          "tools": [], "mcp_servers": [], "model": model_from_args(), "permissionMode": "default",
          "apiKeySource": "none"})
    while True:
        msg = next_message()
        if msg is None:
            return
        kind = msg.get("type")
        if kind == "user":
            text, has_image = message_text_and_image(msg)
            run_turn(text, has_image)
        elif kind == "control_request":
            answer_idle_control(msg)


if __name__ == "__main__":
    try:
        main()
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    sys.exit(0)
