#!/usr/bin/env python3
"""
Hermes Burn Tool Router — train/export a tiny local classifier for Hermes control-path routing.

This is intentionally self-contained: deterministic MD5 hash embeddings, PyTorch training,
SafeTensors export, and Burn/Rust parity vectors.
"""

from __future__ import annotations

import json
import os
import random
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn

EMBEDDING_DIM = 384
HIDDEN_DIM = 256

TOOL_CATEGORIES = OrderedDict({
    "terminal": {
        "tools": ["terminal", "process", "execute_code"],
        "toolsets": ["terminal", "code_execution", "debugging"],
        "patterns": [
            "run this command", "execute shell command", "install dependencies", "pip install", "npm install",
            "cargo build", "cargo check", "start the server", "kill the process", "check disk space",
            "show running processes", "docker compose", "ssh into the machine", "curl this endpoint",
            "run the test suite", "tail the logs", "brew install", "python script", "node command",
        ],
    },
    "file": {
        "tools": ["read_file", "write_file", "patch", "search_files"],
        "toolsets": ["file"],
        "patterns": [
            "read the file", "show me the code", "open this file", "edit the file", "patch the config",
            "write a new file", "search files for", "find the definition", "replace this string",
            "refactor this module", "update the import", "inspect the repo", "grep the codebase",
            "read /tmp/foo.txt", "open src/main.rs", "show README.md", "patch package.json",
            "search in /Users/me/project", "write docs/notes.md", "edit ~/.hermes/config.yaml",
        ],
    },
    "web": {
        "tools": ["web_search", "web_extract"],
        "toolsets": ["web", "search"],
        "patterns": [
            "search the web", "look up current news", "research this", "fetch this url", "extract this page",
            "latest version", "documentation for", "what is happening with", "find information about",
            "google this", "check the docs", "read this website",
        ],
    },
    "x_search": {
        "tools": ["x_search"],
        "toolsets": ["x_search"],
        "patterns": [
            "search x for trending coins", "scan twitter", "what is CT saying", "find tweets about this token",
            "x alpha", "twitter thread", "search recent posts", "monitor crypto twitter", "trending on x",
            "grok x search", "tweets from founders", "social sentiment on x",
        ],
    },
    "browser": {
        "tools": ["browser_navigate", "browser_snapshot", "browser_click", "browser_type", "browser_scroll", "browser_back", "browser_press", "browser_get_images", "browser_vision", "browser_console", "browser_cdp", "browser_dialog"],
        "toolsets": ["browser"],
        "patterns": [
            "go to the website", "click the button", "fill in the form", "take a screenshot", "inspect the UI",
            "browser automation", "login to the site", "scroll the page", "check browser console",
            "interact with the page", "visual page inspection", "capture screenshot",
        ],
    },
    "memory": {
        "tools": ["memory", "session_search"],
        "toolsets": ["memory", "session_search"],
        "patterns": [
            "remember this", "save this preference", "forget that", "what did we discuss", "search past sessions",
            "recall our last conversation", "what do you know about me", "update your memory",
            "find the session where", "previous conversation", "session history",
        ],
    },
    "skills": {
        "tools": ["skills_list", "skill_view", "skill_manage"],
        "toolsets": ["skills"],
        "patterns": [
            "load the skill", "list skills", "install a skill", "create a skill", "update the skill",
            "save this as a skill", "skill instructions", "what skills are available", "view skill",
        ],
    },
    "delegation": {
        "tools": ["delegate_task", "mixture_of_agents"],
        "toolsets": ["delegation", "moa"],
        "patterns": [
            "spawn a subagent", "delegate this", "run in parallel", "ask multiple agents", "sub-agent",
            "split this into workers", "orchestrate agents", "get another agent to review", "parallel workstreams",
        ],
    },
    "media_generation": {
        "tools": ["image_generate", "video_generate", "text_to_speech"],
        "toolsets": ["image_gen", "video_gen", "tts"],
        "patterns": [
            "generate an image", "make a picture", "create artwork", "text to speech", "say this out loud",
            "voice memo", "generate a video", "make an animation", "create a logo", "render this prompt",
        ],
    },
    "media_analysis": {
        "tools": ["vision_analyze", "video_analyze"],
        "toolsets": ["vision", "video"],
        "patterns": [
            "analyze this image", "what is in this picture", "read the screenshot", "ocr this", "inspect the video",
            "describe the image", "look at this photo", "what does this chart show", "visual analysis",
        ],
    },
    "messaging": {
        "tools": ["send_message", "clarify"],
        "toolsets": ["messaging", "clarify"],
        "patterns": [
            "send a message", "post to telegram", "notify the group", "ask the user", "forward this",
            "message discord", "send this to slack", "deliver to the channel", "ask for clarification",
        ],
    },
    "cron": {
        "tools": ["cronjob"],
        "toolsets": ["cronjob"],
        "patterns": [
            "schedule this", "run every hour", "create a cron", "pause the job", "resume cron", "remove scheduled job",
            "deliver to this topic", "run the job now", "list cron jobs", "recurring scan", "set up daily automation",
        ],
    },
    "hermes_cli": {
        "tools": ["hermes cli commands", "slash commands", "gateway commands", "config commands"],
        "toolsets": ["hermes-cli", "hermes-telegram", "hermes-cron"],
        "patterns": [
            "hermes config set", "hermes tools enable", "hermes skills list", "hermes gateway restart",
            "hermes doctor", "hermes model", "hermes setup", "hermes auth list", "hermes profile list",
            "hermes mcp add", "/model", "/reasoning high", "/fast", "/commands", "/restart", "/platforms",
            "/topic status", "/sethome", "/voice on", "/toolsets", "configure hermes", "change provider",
        ],
    },
    "todo": {
        "tools": ["todo"],
        "toolsets": ["todo"],
        "patterns": [
            "add a todo", "make a task list", "mark this done", "what is on my todo", "prioritize tasks",
            "track the plan", "update the task", "create todos", "complete the checklist",
        ],
    },
    "smart_home": {
        "tools": ["ha_list_entities", "ha_get_state", "ha_list_services", "ha_call_service"],
        "toolsets": ["homeassistant"],
        "patterns": [
            "turn on the lights", "set thermostat", "home assistant", "smart home", "lock the door",
            "check sensors", "turn off fan", "set light brightness", "garage door", "climate control",
        ],
    },
    "kanban": {
        "tools": ["kanban_show", "kanban_list", "kanban_complete", "kanban_block", "kanban_heartbeat", "kanban_comment", "kanban_create", "kanban_link", "kanban_unblock"],
        "toolsets": ["kanban"],
        "patterns": [
            "kanban task", "claim the work item", "mark kanban complete", "block this task", "heartbeat the board",
            "create a kanban ticket", "link dependent task", "show board", "dispatch workers", "multi-agent board",
        ],
    },
    "social_platforms": {
        "tools": ["discord", "discord_admin", "yb_query_group_info", "yb_send_dm", "yb_search_sticker", "yb_send_sticker"],
        "toolsets": ["discord", "discord_admin", "yuanbao"],
        "patterns": [
            "fetch discord messages", "search discord members", "pin message", "assign discord role", "create discord thread",
            "yuanbao group info", "send yuanbao dm", "search sticker", "query group members", "moderate discord",
        ],
    },
    "productivity": {
        "tools": ["feishu_doc_read", "feishu_drive_list_comments", "feishu_drive_reply_comment", "spotify_playback", "spotify_search", "spotify_queue"],
        "toolsets": ["feishu_doc", "feishu_drive", "spotify"],
        "patterns": [
            "read feishu doc", "reply to lark comment", "list document comments", "play spotify", "queue this song",
            "search spotify", "manage playlist", "feishu drive", "lark document", "music playback",
        ],
    },
    "computer_use": {
        "tools": ["computer_use"],
        "toolsets": ["computer_use"],
        "patterns": [
            "control the desktop", "use my computer", "move the mouse", "press keys on mac", "background desktop automation",
            "click without browser", "macos computer use", "take desktop screenshot", "drag the window", "keyboard automation",
        ],
    },
})

CATEGORY_NAMES = list(TOOL_CATEGORIES.keys())
NUM_CATEGORIES = len(CATEGORY_NAMES)


def hash_embed(text: str, dim: int = EMBEDDING_DIM) -> np.ndarray:
    import hashlib

    words = text.lower().split()
    vec = np.zeros(dim, dtype=np.float32)
    for i, word in enumerate(words):
        h = hashlib.md5(word.encode()).digest()
        for j in range(0, len(h), 4):
            chunk = int.from_bytes(h[j:j + 4], "little")
            idx = chunk % dim
            val = (chunk % 1000 - 500) / 500.0
            vec[idx] += val * (1.0 / (1 + i * 0.1))
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec


class ToolRouter(nn.Module):
    def __init__(self, input_dim: int = EMBEDDING_DIM, hidden_dim: int = HIDDEN_DIM, num_classes: int = NUM_CATEGORIES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def generate_training_data(samples_per_category: int = 900):
    prefixes = ["", "please ", "can you ", "I need you to ", "hey ", "yo ", "could you ", "go ahead and ", "quickly "]
    suffixes = ["", " please", " now", " asap", " for me", ".", "!", " thanks", " thx"]
    contexts = ["the project", "my app", "the server", "this repo", "the dashboard", "the gateway", "the agent", "the channel"]

    texts, labels = [], []
    for cat_idx, (_cat_name, cat_data) in enumerate(TOOL_CATEGORIES.items()):
        for _ in range(samples_per_category):
            pattern = random.choice(cat_data["patterns"])
            if random.random() < 0.35:
                pattern = f"{pattern} {random.choice(contexts)}"
            texts.append(f"{random.choice(prefixes)}{pattern}{random.choice(suffixes)}".strip())
            labels.append(cat_idx)

    anchors = {
        "terminal": ["run ls -la in the terminal", "cargo check this repo", "start the local dev server"],
        "file": ["read the main.py file", "patch the config file", "search files for this symbol", "read /tmp/foo.txt", "open src/main.rs", "show README.md"],
        "web": ["search google for rust burn framework", "extract this documentation page", "research current news"],
        "x_search": ["search X for trending AI coins", "scan twitter for Base alpha", "what is crypto twitter saying"],
        "browser": ["click the login button on the page", "fill in the website form", "take a browser screenshot"],
        "memory": ["remember that I prefer dark themes", "search our previous conversation", "update your memory"],
        "skills": ["list available skills", "load the hermes-agent skill", "create a reusable skill"],
        "delegation": ["delegate this complex analysis", "spawn three workers", "run subagents in parallel"],
        "media_generation": ["generate an image of a cat", "say this out loud", "create a short video"],
        "media_analysis": ["analyze this image", "what is in the screenshot", "inspect this video"],
        "messaging": ["send a message to telegram", "notify the group chat", "ask the user to clarify"],
        "cron": ["schedule this to run every hour", "list scheduled cron jobs", "pause the recurring job"],
        "hermes_cli": ["hermes tools enable web", "run /model and show hermes commands", "/restart gateway"],
        "todo": ["add a task to my todo list", "mark the todo done", "show my task list"],
        "smart_home": ["turn on the living room lights", "set thermostat temperature", "check smart home sensors"],
        "kanban": ["show the kanban board", "block this kanban task", "heartbeat the worker task"],
        "social_platforms": ["fetch discord messages", "assign a discord role", "send yuanbao dm"],
        "productivity": ["read feishu doc", "play spotify", "reply to lark comment"],
        "computer_use": ["control the mac desktop", "move the mouse", "take a desktop screenshot"],
    }
    cat_to_idx = {name: idx for idx, name in enumerate(CATEGORY_NAMES)}
    for cat_name, examples in anchors.items():
        for example in examples:
            for _ in range(90):
                texts.append(example)
                labels.append(cat_to_idx[cat_name])

    combined = list(zip(texts, labels))
    random.shuffle(combined)
    return list(zip(*combined))


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    print(f"[TRAIN] Hermes Burn Tool Router — {NUM_CATEGORIES} categories")
    print(f"[TRAIN] Categories: {', '.join(CATEGORY_NAMES)}")

    texts, labels = generate_training_data()
    print(f"[TRAIN] Generated {len(texts)} examples")
    X = np.array([hash_embed(t) for t in texts], dtype=np.float32)
    y = np.array(labels, dtype=np.int64)

    n_val = len(X) // 10
    X_train, X_val = torch.tensor(X[n_val:]), torch.tensor(X[:n_val])
    y_train, y_val = torch.tensor(y[n_val:]), torch.tensor(y[:n_val])

    model = ToolRouter()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[TRAIN] Train={len(X_train)} Val={len(X_val)} Params={n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    best_val_acc = 0.0
    for epoch in range(60):
        model.train()
        perm = torch.randperm(len(X_train))
        for i in range(0, len(X_train), 96):
            batch_idx = perm[i:i + 96]
            logits = model(X_train[batch_idx])
            loss = criterion(logits, y_train[batch_idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val)
            val_acc = (val_logits.argmax(1) == y_val).float().mean().item()
            val_loss = criterion(val_logits, y_val).item()
        best_val_acc = max(best_val_acc, val_acc)
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch + 1}: val_acc={val_acc:.4f} val_loss={val_loss:.4f} best={best_val_acc:.4f}")

    model.eval()
    with torch.no_grad():
        train_acc = (model(X_train).argmax(1) == y_train).float().mean().item()
        val_acc = (model(X_val).argmax(1) == y_val).float().mean().item()

    test_input = torch.randn(1, EMBEDDING_DIM)
    for _ in range(100):
        with torch.no_grad():
            _ = model(test_input)
    t0 = time.perf_counter()
    for _ in range(10000):
        with torch.no_grad():
            _ = model(test_input)
    py_us = (time.perf_counter() - t0) / 10000 * 1e6

    from safetensors.torch import save_file

    state = model.state_dict()
    tensors = {
        "linear1_w": state["net.0.weight"].contiguous(),
        "linear1_b": state["net.0.bias"].contiguous(),
        "ln1_w": state["net.2.weight"].contiguous(),
        "ln1_b": state["net.2.bias"].contiguous(),
        "linear2_w": state["net.3.weight"].contiguous(),
        "linear2_b": state["net.3.bias"].contiguous(),
        "ln2_w": state["net.5.weight"].contiguous(),
        "ln2_b": state["net.5.bias"].contiguous(),
        "output_w": state["net.6.weight"].contiguous(),
        "output_b": state["net.6.bias"].contiguous(),
    }

    out_dir = os.path.dirname(os.path.abspath(__file__))
    save_file(tensors, os.path.join(out_dir, "tool_router.safetensors"))

    test_texts = [
        "run ls -la in the terminal",
        "read the main.py file",
        "search google for rust burn framework",
        "search X for trending AI coins",
        "click the login button on the page",
        "remember that I prefer dark themes",
        "list available skills",
        "delegate this complex analysis",
        "generate an image of a cat",
        "analyze this image",
        "send a message to telegram",
        "schedule this to run every hour",
        "hermes tools enable web",
        "add a task to my todo list",
        "turn on the living room lights",
        "show the kanban board",
        "fetch discord messages",
        "play spotify",
        "control the mac desktop",
    ]
    test_embeddings = torch.tensor(np.array([hash_embed(t) for t in test_texts]), dtype=torch.float32)
    test_outputs = model(test_embeddings).detach()
    save_file({"test_input": test_embeddings.contiguous(), "test_output": test_outputs.contiguous()}, os.path.join(out_dir, "test_vectors.safetensors"))

    preds = test_outputs.argmax(1)
    print("\n[TEST] Routing predictions:")
    for text, pred_idx, logits in zip(test_texts, preds, test_outputs):
        conf = torch.softmax(logits, 0)[pred_idx].item()
        print(f"  {text!r} -> {CATEGORY_NAMES[pred_idx]} ({conf:.0%})")

    meta = {
        "categories": CATEGORY_NAMES,
        "num_categories": NUM_CATEGORIES,
        "embedding_dim": EMBEDDING_DIM,
        "hidden_dim": HIDDEN_DIM,
        "n_params": n_params,
        "train_acc": train_acc,
        "val_acc": val_acc,
        "python_inference_us": py_us,
        "tools_per_category": {name: data["tools"] for name, data in TOOL_CATEGORIES.items()},
        "toolsets_per_category": {name: data["toolsets"] for name, data in TOOL_CATEGORIES.items()},
    }
    with open(os.path.join(out_dir, "tool_router_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n[TRAIN] Final train_acc={train_acc:.4f} val_acc={val_acc:.4f} python_us={py_us:.1f}")
    print("✅ Exported: tool_router.safetensors, test_vectors.safetensors, tool_router_meta.json")


if __name__ == "__main__":
    main()
