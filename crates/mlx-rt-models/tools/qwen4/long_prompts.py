#!/usr/bin/env python3
"""Writes the token ids of the long prompts `reference.py` exports, from a Qwen4 checkpoint's own
tokenizer and chat encoder.

    python -I long_prompts.py --model <checkpoint directory> --out <JSON file> [--sizes 4000 16000]

It runs the checkpoint directory's tokenization_qwen4.py and encoding_qwen4.py: read them before
running this. Local files only; needs transformers and tiktoken.

Each prompt is a conversation with thinking switched off: a system message, and a user message
that lists made-up mails (Chinese and English, no two alike) and asks a question about them. The
list is as long as it takes for the prompt to reach the size asked for, so the prompts are well
past what one attention layer reads in full and nothing in them repeats exactly.

Output: {"prompts": [{"name": "mails-<size>", "tokens": [...]}]}
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import sys
import types


def load(directory: str, name: str):
    """The checkpoint directory as a package: its files import each other relatively."""
    package = types.ModuleType("qwen4_files")
    package.__path__ = [directory]
    sys.modules.setdefault("qwen4_files", package)
    spec = importlib.util.spec_from_file_location(f"qwen4_files.{name}", os.path.join(directory, name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


SYSTEM = "你是一个邮件分拣助手。只按要求回答，不要多说。"
QUESTION = "以上是全部邮件。哪几封需要在本周内回复？只列编号，并各用一句话说明原因。"

ZH_PEOPLE = ["王磊", "李娜", "张伟", "刘洋", "陈静", "杨帆", "赵敏", "黄涛", "周琳", "吴昊", "徐蕾", "孙越", "马骁", "朱婷", "胡斌", "郭晴"]
ZH_TEAMS = ["财务部", "市场部", "法务组", "运维组", "设计组", "采购部", "人事部", "客服中心", "数据组", "前端组", "测试组", "行政部"]
ZH_SUBJECTS = ["季度预算调整", "供应商合同续签", "机房迁移安排", "新员工入职手续", "发票抬头更正", "周会改期", "年会场地确认", "差旅报销退回",
               "接口限流方案", "用户投诉跟进", "安全演练通知", "办公室搬迁", "产品发布排期", "培训报名", "设备领用登记", "审计材料补交"]
ZH_BODIES = [
    "附件是修订后的表格，第 {a} 行的金额从 {b} 元改成了 {c} 元，请在{day}前确认。",
    "原定{day}的会议改到下周，地点换成 {a} 楼 {b} 号会议室，参会人不变。",
    "对方要求把交付日期提前 {a} 天，否则按合同第 {b} 条扣 {c}% 的尾款，您看是否接受。",
    "系统在凌晨 {a} 点到 {b} 点之间会停机维护，期间订单编号 {c} 之后的请求会排队。",
    "上次提到的 {c} 份材料还差 {a} 份，其余已经寄出，快递单号尾号 {b}。",
    "这封只是知会，不需要回复：{day}起门禁卡换成新版，旧卡在月底前仍可使用。",
    "请帮忙核对名单，目前报名 {c} 人，其中 {a} 人还没有填写饮食忌口，{day}截止。",
    "测试环境的第 {a} 轮回归发现 {b} 个阻塞问题，编号从 {c} 开始，详情见链接。",
]
EN_PEOPLE = ["Alice Morgan", "Brian Okafor", "Chloe Tanaka", "Daniel Weiss", "Elena Petrova", "Farid Haddad", "Grace Liu", "Henrik Olsen",
             "Isabel Costa", "Jamal Carter", "Katya Novak", "Liam Byrne"]
EN_TEAMS = ["Finance", "Legal", "Platform", "Design", "Support", "Procurement", "People Ops", "Data", "Security", "Field Sales"]
EN_SUBJECTS = ["Q{a} forecast revision", "Renewal terms for the hosting contract", "Datacenter move, phase {a}", "Onboarding checklist",
               "Invoice {c} needs a corrected address", "Standup moved", "Venue shortlist", "Expense report returned",
               "Rate limiting proposal", "Escalation from a customer", "Fire drill", "Release train {a}.{b}", "Laptop refresh", "Audit follow-up"]
EN_BODIES = [
    "The attached sheet changes line {a} from {b} to {c} dollars. Please confirm by {day}.",
    "We are moving {day}'s review to next week; room {a}-{b}, same attendees.",
    "The vendor wants delivery {a} days earlier or they withhold {b}% under clause {c}. Do we accept?",
    "No reply needed: starting {day} the old badges stop working on floor {a}.",
    "Regression round {a} found {b} blockers starting at ticket {c}; details in the link.",
    "{c} people signed up so far and {a} have not sent their travel dates. The deadline is {day}.",
    "Could you approve the purchase order ending in {c}? It has been waiting for {a} days and the quote expires {day}.",
]
ZH_DAYS = ["周一", "周二", "周三", "周四", "周五", "本周六", "下周一", "月底"]
EN_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "the 15th", "end of month"]


def mail(index: int, rng: random.Random) -> str:
    a, b, c = rng.randrange(2, 30), rng.randrange(31, 900), rng.randrange(1000, 99999)
    if rng.random() < 0.6:
        body = " ".join(rng.choice(ZH_BODIES).format(a=a, b=b, c=c, day=rng.choice(ZH_DAYS)) for _ in range(rng.randrange(1, 4)))
        return (f"第 {index} 封\n发件人：{rng.choice(ZH_PEOPLE)}（{rng.choice(ZH_TEAMS)}）<user{rng.randrange(1, 9999)}@example.com>\n"
                f"主题：{rng.choice(ZH_SUBJECTS)}（{c}）\n正文：{body}\n\n")
    body = " ".join(rng.choice(EN_BODIES).format(a=a, b=b, c=c, day=rng.choice(EN_DAYS)) for _ in range(rng.randrange(1, 4)))
    return (f"第 {index} 封\nFrom: {rng.choice(EN_PEOPLE)} ({rng.choice(EN_TEAMS)}) <user{rng.randrange(1, 9999)}@example.com>\n"
            f"Subject: {rng.choice(EN_SUBJECTS).format(a=a, b=b, c=c)}\nBody: {body}\n\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", type=int, nargs="+", default=[4000, 16000])
    a = ap.parse_args()
    model = os.path.abspath(a.model)
    load(model, "encoding_qwen4")
    tokenization = load(model, "tokenization_qwen4")
    config = json.load(open(os.path.join(model, "tokenizer_config.json"), encoding="utf-8"))
    for key in ("tokenizer_class", "auto_map"):
        config.pop(key, None)
    from transformers import AddedToken
    config["added_tokens_decoder"] = {int(k): AddedToken(**{f: v for f, v in t.items() if f != "special"}, special=t.get("special", False))
                                      for k, t in config["added_tokens_decoder"].items()}
    tokenizer = tokenization.Qwen4Tokenizer(os.path.join(model, "tiktoken.model"), **config)

    def render(mails: list[str]) -> list[int]:
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "".join(mails) + QUESTION}]
        return list(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False))

    prompts = []
    for size in a.sizes:
        rng = random.Random(size)
        mails, used = [], 0
        while used < size:
            text = mail(len(mails) + 1, rng)
            mails.append(text)
            used += len(tokenizer.tokenize_segment(text, allow_special=False))
        tokens = render(mails)
        while len(tokens) < size:
            mails.append(mail(len(mails) + 1, rng))
            tokens = render(mails)
        prompts.append({"name": f"mails-{size}", "tokens": [int(t) for t in tokens]})
        print(f"mails-{size}: {len(mails)} mails, {len(tokens)} tokens")
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"prompts": prompts}, f)


if __name__ == "__main__":
    main()
