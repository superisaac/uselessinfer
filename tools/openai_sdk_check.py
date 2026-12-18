#!/usr/bin/env python3
"""Run the official OpenAI Python SDK against `uselessinfer serve` (needs `pip install openai`; nothing else is imported).

    zig-out/bin/uselessinfer serve -m MODEL.gguf --port 8000 &
    python3 -I tools/openai_sdk_check.py --url http://127.0.0.1:8000/v1

It lists the models, asks a chat completion with and without streaming (with usage and logprobs), a text completion with a
stop string, and checks that a bad request raises the SDK's own error type. Exits 0 when everything behaves.
"""
import argparse
import sys

try:
    import openai
except ImportError:
    sys.exit("the 'openai' package is not installed: pip install openai")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    args = ap.parse_args()
    client = openai.OpenAI(base_url=args.url, api_key="not-needed")

    models = client.models.list()
    model = models.data[0].id
    print("model:", model)

    chat = client.chat.completions.create(model=model, messages=[{"role": "user", "content": "Say hi."}], max_tokens=16, temperature=0)
    print("chat:", repr(chat.choices[0].message.content), chat.choices[0].finish_reason, chat.usage)
    assert chat.choices[0].message.role == "assistant" and chat.usage.total_tokens == chat.usage.prompt_tokens + chat.usage.completion_tokens

    parts = []
    usage = None
    for chunk in client.chat.completions.create(model=model, messages=[{"role": "user", "content": "Count to five."}], max_tokens=24,
                                                temperature=0, stream=True, stream_options={"include_usage": True}):
        if chunk.usage:
            usage = chunk.usage
        if chunk.choices and chunk.choices[0].delta.content:
            parts.append(chunk.choices[0].delta.content)
    print("stream:", repr("".join(parts)), usage)
    assert parts and usage is not None

    lp = client.chat.completions.create(model=model, messages=[{"role": "user", "content": "Hi"}], max_tokens=4, temperature=0,
                                        logprobs=True, top_logprobs=2)
    assert lp.choices[0].logprobs.content and lp.choices[0].logprobs.content[0].top_logprobs

    comp = client.completions.create(model=model, prompt="1, 2, 3, 4,", max_tokens=20, temperature=0, stop=["8"])
    print("completion:", repr(comp.choices[0].text), comp.choices[0].finish_reason)
    assert "8" not in comp.choices[0].text

    try:
        client.chat.completions.create(model=model, messages=[], max_tokens=4)
    except openai.BadRequestError as e:
        print("bad request:", e.status_code, e.message)
    else:
        sys.exit("an empty conversation was accepted")
    print("ok")


if __name__ == "__main__":
    main()
