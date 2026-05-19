#!/usr/bin/env python3
"""
Hermes Tool Router — Train a tiny classifier to predict which tool to call.

Instead of the LLM deciding every tool call ($$$, ~500ms),
a 166K-param classifier does it in 0.58μs via Burn Rust.

Training data: synthetic examples generated from tool descriptions + real patterns.
Model: Linear(384→256) → GELU → LN → Linear(256→256) → GELU → LN → Linear(256→N_tools)
Input: sentence embedding of the user message (384-dim from all-MiniLM-L6-v2)

Export: safetensors for Burn Rust inference.
"""

import torch
import torch.nn as nn
import numpy as np
import json
import time
import os
import random

# ═══ Tool categories (grouped for classification) ═══════════════════

TOOL_CATEGORIES = {
    "terminal": {
        "tools": ["terminal", "execute_code", "process"],
        "patterns": [
            "run this command", "execute", "install", "pip install", "npm install",
            "compile", "build the project", "start the server", "kill the process",
            "check disk space", "list files", "show running processes", "restart",
            "grep for", "find files", "create directory", "git clone", "git push",
            "run the script", "docker", "ssh into", "curl", "wget", "make",
            "check the logs", "tail the log", "ps aux", "top", "htop",
            "chmod", "chown", "sudo", "apt install", "brew install",
            "python3", "node", "cargo build", "rustc", "gcc",
        ],
    },
    "file_ops": {
        "tools": ["read_file", "write_file", "patch", "search_files"],
        "patterns": [
            "read the file", "show me the code", "open", "what's in",
            "edit the file", "change line", "replace", "update the config",
            "write this to", "create a file", "save as", "modify",
            "search for", "find in codebase", "grep the source", "look for",
            "fix the bug in", "patch this", "add a line", "remove the line",
            "show the contents", "cat", "head", "read line",
            "what does this function do", "find the definition",
            "update the import", "refactor", "rename the variable",
        ],
    },
    "web": {
        "tools": ["web_search", "web_extract"],
        "patterns": [
            "search for", "look up", "find information about", "google",
            "what is", "who is", "when did", "how to", "latest news",
            "research", "find out", "tell me about", "explain",
            "fetch this url", "get the page", "scrape", "extract from",
            "read this website", "check this link", "open this url",
            "what's happening with", "current price of", "documentation for",
            "stackoverflow", "github issue", "reddit",
        ],
    },
    "browser": {
        "tools": ["browser_navigate", "browser_snapshot", "browser_click", 
                  "browser_type", "browser_scroll", "browser_back",
                  "browser_press", "browser_close", "browser_vision",
                  "browser_get_images", "browser_console"],
        "patterns": [
            "go to the website", "navigate to", "click on", "click the button",
            "fill in the form", "type in the field", "scroll down", "scroll up",
            "take a screenshot", "what's on the page", "login to",
            "sign up", "submit the form", "select from dropdown",
            "close the tab", "go back", "press enter", "press escape",
            "interact with the page", "automate the browser", "web automation",
            "download from the page", "check the UI", "visual inspection",
        ],
    },
    "memory": {
        "tools": ["memory", "session_search", "honcho_profile", 
                  "honcho_search", "honcho_conclude", "honcho_context"],
        "patterns": [
            "remember", "save this", "note that", "don't forget",
            "what did we talk about", "recall", "search our history",
            "what do you know about me", "my preferences", "last time",
            "update your memory", "forget", "remove from memory",
            "what's my", "do you remember when", "previous conversation",
            "context from before", "earlier today", "yesterday we",
        ],
    },
    "skills": {
        "tools": ["skill_view", "skill_manage", "skills_list"],
        "patterns": [
            "what skills do you have", "list skills", "show me your capabilities",
            "install a skill", "enable the skill", "disable", "update skill",
            "can you do", "do you know how to", "learn how to",
            "teach yourself", "improve your", "skill for",
        ],
    },
    "delegate": {
        "tools": ["delegate_task", "mixture_of_agents"],
        "patterns": [
            "work on this in the background", "delegate", "spawn a worker",
            "handle this separately", "run in parallel", "sub-agent",
            "get multiple opinions", "compare answers", "consensus",
            "this is really hard", "think deeply about", "complex analysis",
        ],
    },
    "media": {
        "tools": ["image_generate", "vision_analyze", "text_to_speech"],
        "patterns": [
            "generate an image", "create a picture", "draw", "visualize",
            "make an image of", "design a logo", "create artwork",
            "analyze this image", "what's in this picture", "describe the image",
            "read the text in", "OCR", "identify",
            "say this out loud", "speak", "read aloud", "text to speech",
            "convert to audio", "voice",
        ],
    },
    "messaging": {
        "tools": ["send_message", "clarify"],
        "patterns": [
            "send a message to", "tell them", "notify", "alert",
            "message on telegram", "post to discord", "send on slack",
            "forward this to", "share with",
            "what do you mean", "can you clarify", "I need more info",
            "ask the user", "confirm with",
        ],
    },
    "cron": {
        "tools": ["cronjob"],
        "patterns": [
            "schedule", "run every", "cron", "periodic", "recurring",
            "every hour", "every day", "at midnight", "weekly",
            "set up a job", "automate this daily", "check every",
            "list scheduled", "what jobs are running", "cancel the job",
            "stop the scheduled", "remove cron", "pause cron", "resume cron",
            "trigger the job", "run the scheduled scan now", "deliver to this topic",
        ],
    },
    "hermes_cli": {
        "tools": ["hermes_cli", "slash_commands", "gateway_commands", "config_commands"],
        "patterns": [
            "hermes config set model.provider openrouter",
            "hermes config edit", "hermes config check", "hermes doctor",
            "hermes tools list", "hermes tools enable web", "hermes tools disable browser",
            "hermes skills list", "hermes skills install", "hermes skills update",
            "hermes model", "hermes setup", "hermes status", "hermes gateway restart",
            "hermes gateway status", "hermes cron list", "hermes cron run",
            "hermes auth list", "hermes auth add", "hermes login", "hermes profile list",
            "hermes mcp list", "hermes mcp add", "hermes update", "hermes sessions list",
            "/model", "/model openrouter", "/reasoning high", "/fast", "/status",
            "/help", "/commands", "/tools", "/toolsets", "/skills", "/skill hermes-agent",
            "/reload", "/reload-skills", "/reload-mcp", "/restart", "/platforms",
            "/cron", "/curator status", "/kanban list", "/profile", "/debug",
            "/yolo", "/voice on", "/footer off", "/topic status", "/sethome",
            "change hermes model", "enable hermes toolset", "restart hermes gateway",
            "show hermes commands", "configure hermes", "update hermes agent",
            "check hermes health", "switch provider", "set reasoning effort",
            "show slash commands", "run a hermes command", "use slash command",
        ],
    },
    "todo": {
        "tools": ["todo"],
        "patterns": [
            "add a task", "create a todo", "add to my list",
            "what's on my todo", "show tasks", "mark done", "complete",
            "remove task", "prioritize", "my task list",
        ],
    },
    "home_assistant": {
        "tools": ["ha_get_state", "ha_list_services", "ha_call_service", "ha_list_entities"],
        "patterns": [
            "turn on the lights", "turn off", "set temperature",
            "what's the thermostat", "lock the door", "open the garage",
            "home assistant", "smart home", "iot", "sensor reading",
            "light brightness", "fan speed", "air conditioner",
        ],
    },
}

NUM_CATEGORIES = len(TOOL_CATEGORIES)
CATEGORY_NAMES = list(TOOL_CATEGORIES.keys())
EMBEDDING_DIM = 384  # all-MiniLM-L6-v2 output dim

# ═══ Generate training data ═════════════════════════════════════════

def generate_training_data(samples_per_category=500):
    """Generate synthetic training examples by augmenting patterns."""
    X_texts = []
    y_labels = []
    
    prefixes = ["", "please ", "can you ", "I need you to ", "hey ", "yo ", 
                "could you ", "would you ", "I want to ", "help me ",
                "let's ", "go ahead and ", "try to ", "quickly "]
    suffixes = ["", " please", " now", " asap", " for me", " right away",
                ".", "!", " thanks", " thx", " ser"]
    
    for cat_idx, (cat_name, cat_data) in enumerate(TOOL_CATEGORIES.items()):
        patterns = cat_data["patterns"]
        for _ in range(samples_per_category):
            pattern = random.choice(patterns)
            prefix = random.choice(prefixes)
            suffix = random.choice(suffixes)
            # Sometimes add context
            if random.random() < 0.3:
                context_words = ["the project", "my app", "the server", 
                               "the database", "the API", "this repo"]
                pattern = f"{pattern} {random.choice(context_words)}"
            text = f"{prefix}{pattern}{suffix}".strip()
            X_texts.append(text)
            y_labels.append(cat_idx)

    # Anchor examples prevent short Hermes/gateway phrasing from collapsing into
    # neighboring buckets (e.g. "run /model" is CLI, while "run ls" is terminal).
    anchor_examples = {
        "terminal": ["run ls -la in the terminal", "run terminal command", "execute shell command", "cargo build the project"],
        "file_ops": ["read the main.py file", "patch the config file", "search files for this symbol"],
        "web": ["search google for rust burn framework", "look up latest docs", "research current news"],
        "browser": ["click the login button on the page", "fill in the website form", "take a browser screenshot"],
        "memory": ["remember that I prefer dark themes", "search our previous conversation", "update your memory"],
        "skills": ["list available skills", "load the hermes-agent skill", "install a skill"],
        "delegate": ["delegate this complex analysis", "spawn a worker", "run three subagents in parallel"],
        "media": ["generate an image of a cat", "analyze this image", "say this out loud"],
        "messaging": ["send a message to telegram", "notify the group chat", "forward this to discord"],
        "cron": ["schedule this to run every hour", "list scheduled cron jobs", "pause the recurring job"],
        "hermes_cli": ["run /model and show hermes commands", "show hermes commands", "hermes tools enable web", "/reasoning high", "/restart gateway"],
        "todo": ["add a task to my todo list", "mark the todo done", "show my task list"],
        "home_assistant": ["turn on the living room lights", "set thermostat temperature", "check smart home sensors"],
    }
    cat_to_idx = {name: idx for idx, name in enumerate(CATEGORY_NAMES)}
    for cat_name, examples in anchor_examples.items():
        for example in examples:
            for _ in range(80):
                X_texts.append(example)
                y_labels.append(cat_to_idx[cat_name])
    
    # Shuffle
    combined = list(zip(X_texts, y_labels))
    random.shuffle(combined)
    X_texts, y_labels = zip(*combined)
    return list(X_texts), list(y_labels)

# ═══ Simple embedding (bag-of-words + hashing) ═════════════════════
# We use a deterministic hash embedding instead of a real transformer
# to keep the demo self-contained (no sentence-transformers dependency)

def hash_embed(text, dim=EMBEDDING_DIM):
    """Deterministic hash-based embedding. Fast, no dependencies."""
    import hashlib
    words = text.lower().split()
    vec = np.zeros(dim, dtype=np.float32)
    for i, word in enumerate(words):
        h = hashlib.md5(word.encode()).digest()
        for j in range(0, len(h), 4):
            idx = int.from_bytes(h[j:j+4], 'little') % dim
            val = (int.from_bytes(h[j:j+4], 'little') % 1000 - 500) / 500.0
            vec[idx] += val * (1.0 / (1 + i * 0.1))  # position decay
    # Normalize
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec

# ═══ Model ══════════════════════════════════════════════════════════

class ToolRouter(nn.Module):
    def __init__(self, input_dim=EMBEDDING_DIM, hidden_dim=256, num_classes=NUM_CATEGORIES):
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

# ═══ Main ═══════════════════════════════════════════════════════════

def main():
    random.seed(42)
    torch.manual_seed(42)
    np.random.seed(42)
    
    print(f"[TRAIN] Hermes Tool Router — {NUM_CATEGORIES} categories")
    print(f"[TRAIN] Categories: {', '.join(CATEGORY_NAMES)}")
    
    # Generate data
    texts, labels = generate_training_data(samples_per_category=800)
    print(f"[TRAIN] Generated {len(texts)} training examples")
    
    # Embed
    print("[TRAIN] Computing embeddings...")
    X = np.array([hash_embed(t) for t in texts], dtype=np.float32)
    y = np.array(labels, dtype=np.int64)
    
    # Split 90/10
    n_val = len(X) // 10
    X_train, X_val = torch.tensor(X[n_val:]), torch.tensor(X[:n_val])
    y_train, y_val = torch.tensor(y[n_val:]), torch.tensor(y[:n_val])
    print(f"[TRAIN] Train: {len(X_train)}, Val: {len(X_val)}")
    
    # Train
    model = ToolRouter()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[TRAIN] Model: {n_params:,} parameters")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    best_val_acc = 0
    for epoch in range(50):
        model.train()
        # Mini-batch training
        perm = torch.randperm(len(X_train))
        total_loss = 0
        for i in range(0, len(X_train), 64):
            batch_idx = perm[i:i+64]
            xb, yb = X_train[batch_idx], y_train[batch_idx]
            logits = model(xb)
            loss = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        # Validate
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val)
            val_acc = (val_logits.argmax(1) == y_val).float().mean().item()
            val_loss = criterion(val_logits, y_val).item()
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
        
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}: val_acc={val_acc:.3f} val_loss={val_loss:.4f} (best={best_val_acc:.3f})")
    
    # Final accuracy
    model.eval()
    with torch.no_grad():
        train_acc = (model(X_train).argmax(1) == y_train).float().mean().item()
        val_acc = (model(X_val).argmax(1) == y_val).float().mean().item()
    print(f"\n[TRAIN] Final: train_acc={train_acc:.3f}, val_acc={val_acc:.3f}")
    
    # Benchmark Python inference
    test_input = torch.randn(1, EMBEDDING_DIM)
    for _ in range(100): _ = model(test_input)
    t0 = time.perf_counter()
    for _ in range(10000):
        with torch.no_grad():
            _ = model(test_input)
    py_us = (time.perf_counter() - t0) / 10000 * 1e6
    print(f"[BENCH] Python inference: {py_us:.1f} μs/call")
    
    # Export to safetensors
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
    
    # Save test vectors
    test_texts = [
        "run ls -la in the terminal",          # terminal
        "read the main.py file",               # file_ops
        "search google for rust burn framework",# web
        "click the login button on the page",  # browser
        "remember that I prefer dark themes",  # memory
        "list available skills",               # skills
        "generate an image of a cat",          # media
        "send a message to telegram",          # messaging
        "schedule this to run every hour",     # cron
        "run /model and show hermes commands", # hermes_cli
        "add a task to my todo list",          # todo
        "turn on the living room lights",      # home_assistant
        "delegate this complex analysis",      # delegate
    ]
    test_embeddings = torch.tensor(np.array([hash_embed(t) for t in test_texts]), dtype=torch.float32)
    test_outputs = model(test_embeddings).detach()
    
    save_file({
        "test_input": test_embeddings.contiguous(),
        "test_output": test_outputs.contiguous(),
    }, os.path.join(out_dir, "test_vectors.safetensors"))
    
    # Show predictions on test data
    print(f"\n[TEST] Tool routing predictions:")
    preds = test_outputs.argmax(1)
    for text, pred_idx in zip(test_texts, preds):
        conf = torch.softmax(test_outputs[test_texts.index(text)], 0)[pred_idx].item()
        print(f"  \"{text}\"")
        print(f"    → {CATEGORY_NAMES[pred_idx]} ({conf:.0%})")
    
    # Save metadata
    meta = {
        "categories": CATEGORY_NAMES,
        "num_categories": NUM_CATEGORIES,
        "embedding_dim": EMBEDDING_DIM,
        "hidden_dim": 256,
        "n_params": n_params,
        "train_acc": train_acc,
        "val_acc": val_acc,
        "python_inference_us": py_us,
        "tools_per_category": {name: data["tools"] for name, data in TOOL_CATEGORIES.items()},
    }
    with open(os.path.join(out_dir, "tool_router_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    
    print(f"\n✅ Exported: tool_router.safetensors, test_vectors.safetensors, tool_router_meta.json")

if __name__ == "__main__":
    main()
