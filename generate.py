import os
import sys
import json
import time
import datetime
import feedparser
import requests
import trafilatura

sys.stdout.reconfigure(line_buffering=True)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
KIMI_API_KEY = os.environ.get("KIMI_API_KEY")

def parse_json_safe(text):
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return json.loads(text)

def get_candidate_models():
    if not GEMINI_API_KEY:
        return []
    print("正在获取可用的 Gemini 模型列表...")
    try:
        res = requests.get(
            f"[https://generativelanguage.googleapis.com/v1beta/models?key=](https://generativelanguage.googleapis.com/v1beta/models?key=){GEMINI_API_KEY}",
            timeout=30
        )
        res.raise_for_status()
        all_models = [
            m["name"] for m in res.json().get("models", [])
            if "generateContent" in m.get("supportedGenerationMethods", [])
        ]
    except Exception as e:
        print(f"获取 Gemini 模型列表失败: {e}")
        return []

    exclude = ("tts", "image", "vision", "audio", "embedding", "aqa", "robotics")
    clean = [m for m in all_models if not any(x in m.lower() for x in exclude)]

    def sort_models(lst):
        stable = [m for m in lst if "preview" not in m.lower() and "exp" not in m.lower()]
        others = [m for m in lst if m not in stable]
        return list(reversed(stable)) + list(reversed(others))

    pro_models = sort_models([m for m in clean if "pro" in m.lower()])[:2]
    flash_models = sort_models([m for m in clean if "flash" in m.lower() and "lite" not in m.lower()])
    lite_models = sort_models([m for m in clean if "lite" in m.lower()])

    # 顺序：Gemini Pro -> 所有标准 Flash -> Lite
    ordered = pro_models + flash_models + lite_models
    return ordered if ordered else clean[:5]

CANDIDATE_MODELS = get_candidate_models()
print(f"Gemini 优先级队列 ({len(CANDIDATE_MODELS)}个): {CANDIDATE_MODELS}")

def call_kimi(prompt, expect_json=True):
    if not KIMI_API_KEY:
        raise RuntimeError("未配置 KIMI_API_KEY，无法使用 Kimi 兜底")

    url = "[https://api.moonshot.cn/v1/chat/completions](https://api.moonshot.cn/v1/chat/completions)"
    headers = {
        "Authorization": f"Bearer {KIMI_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "kimi-k3.1-pro",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.4
    }
    if expect_json:
        payload["response_format"] = {"type": "json_object"}

    last_err = None
    for attempt in range(2):
        try:
            print(f"正在调用 Kimi 兜底模型 (kimi-k3.1-pro)...")
            resp = requests.post(url, headers=headers, json=payload, timeout=120)
            if resp.status_code in (429, 500, 503):
                print(f"Kimi 繁忙 ({resp.status_code})，5 秒后重试...")
                time.sleep(5)
                continue
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"]
            print("Kimi 兜底调用成功！")
            return parse_json_safe(text) if expect_json else text
        except Exception as e:
            last_err = e
            print(f"Kimi 调用异常: {e}")
            time.sleep(3)
    raise RuntimeError(f"Kimi 兜底调用也失败了: {last_err}")

def call_llm(prompt, expect_json=True):
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.4}
    }
    if expect_json:
        payload["generationConfig"]["responseMimeType"] = "application/json"

    # 1. 先一路尝试 Gemini（Pro -> Flash -> Lite）
    last_err = None
    for model in list(CANDIDATE_MODELS):
        url = f"[https://generativelanguage.googleapis.com/v1beta/](https://generativelanguage.googleapis.com/v1beta/){model}:generateContent?key={GEMINI_API_KEY}"
        for attempt in range(2):
            try:
                resp = requests.post(url, json=payload, timeout=75)
                if resp.status_code == 404:
                    print(f"Gemini {model} 不存在 (404)，跳过")
                    break
                if resp.status_code == 429:
                    print(f"Gemini {model} 限流 (429)，切换下一个...")
                    break
                if resp.status_code in (500, 503):
                    print(f"Gemini {model} 繁忙 ({resp.status_code})，5 秒后重试...")
                    time.sleep(5)
                    continue
                resp.raise_for_status()
                text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
                print(f"调用成功，使用 Gemini 模型: {model}")
                if model in CANDIDATE_MODELS:
                    CANDIDATE_MODELS.remove(model)
                    CANDIDATE_MODELS.insert(0, model)
                return parse_json_safe(text) if expect_json else text
            except Exception as e:
                last_err = e
                print(f"Gemini {model} 调用异常: {e}")
                time.sleep(3)

    # 2. Gemini 全线（含最低配 Lite）都失败后，自动切 Kimi 兜底
    print(f"Gemini 所有模型均不可用（最后错误: {last_err}），自动切换 Kimi 兜底...")
    return call_kimi(prompt, expect_json=expect_json)

def fetch_candidates(sources):
    print("正在抓取 RSS 订阅源...")
    candidates = []
    for src in sources:
        if not src.get("enabled", True):
            continue
        try:
            feed = feedparser.parse(src["url"])
            for entry in feed.entries[:6]:
                candidates.append({
                    "source": src["name"],
                    "lang": src.get("lang", "en"),
                    "category": src.get("category", "通识"),
                    "title": entry.get("title", "").strip(),
                    "link": entry.get("link", ""),
                    "summary": entry.get("summary", "")[:400]
                })
        except Exception as e:
            print(f"抓取失败 {src['name']}: {e}")
    print(f"共抓取到 {len(candidates)} 篇候选文章")
    return candidates

def extract_full_text(url, fallback_summary):
    try:
        downloaded = trafilatura.fetch_url(url)
        if downloaded:
            text = trafilatura.extract(downloaded, include_comments=False, include_tables=False)
            if text and len(text) > 300:
                return text[:12000]
    except Exception as e:
        print(f"正文提取失败 {url}: {e}")
    return fallback_summary

def main():
    with open("config.json", "r", encoding="utf-8") as f:
        config = json.load(f)

    candidates = fetch_candidates(config["sources"])
    if not candidates:
        raise RuntimeError("未能抓取到任何候选文章")

    print("第 1 步：正在选稿...")
    ai_freq_map = {
        "off": "彻底不选 AI 或科技类文章",
        "occasional": "AI 前沿文章仅在遇到极具洞察力、对个人工作思考有实用价值时才选最多 1 篇，否则全选人文社科",
        "daily": "尽量包含 1 篇 AI 前沿与实用思考文章"
    }
    select_prompt = f"""
你是《日知 · The Folio》的主编。请从以下候选文章列表中，选出最值得深度阅读的 {config['daily_count']} 篇文章。
【固定选稿守则】：{config['editor_rules']}
【AI 板块频率】：{ai_freq_map.get(config.get('ai_frequency', 'occasional'))}
【读者给今日主编的特别留言（最高优先级）】：{config.get('tomorrow_note') or '无'}

候选列表（JSON）：
{json.dumps([{"idx": i, "source": c["source"], "category": c["category"], "title": c["title"], "summary": c["summary"]} for i, c in enumerate(candidates)], ensure_ascii=False)}

请严格返回 JSON 格式：{{"selected_indices": [整数索引列表]}}
"""
    selected = call_llm(select_prompt)
    indices = selected.get("selected_indices", [0, 1])[:config["daily_count"]]
    print(f"选定文章索引: {indices}")

    articles = []
    english_corpus = []

    for count, idx in enumerate(indices, 1):
        if idx >= len(candidates):
            continue
        item = candidates[idx]
        print(f"第 2 步 ({count}/{len(indices)})：正在抓取并精翻《{item['title']}》...")
        raw_text = extract_full_text(item["link"], item["summary"])
        if item["lang"] == "en":
            english_corpus.append(f"【来源：{item['source']}】\n{raw_text[:4000]}")

        process_prompt = f"""
你是人文期刊《日知 · The Folio》的资深译者与编辑。请处理以下文章，输出规范的 JSON。
文章来源：{item['source']} | 原语言：{item['lang']} | 原标题：{item['title']}
原文内容：
{raw_text}

要求：
1. 如果是英文文章，请将完整正文按自然段逐段精翻为流畅、克制、有纸质期刊质感的中文，同时保留对应的英文原段（paragraphs 数组中每项包含 "zh" 和 "en"）。
2. 如果是中文文章，整理好自然段（"en" 留空字符串 ""）。
3. 撰写 2-3 句话的「主编导读」（intro），点明文章核心问题与阅读价值，不要鸡汤。
4. 提供 1-2 条只读的「延伸线索」（clues），例如相关书籍、历史背景或对照视角，不提问、不布置作业。
5. 估算中文阅读时长（如 "约 10 分钟"）。

严格返回 JSON：
{{
  "title": "中文标题",
  "category": "学科标签（2-4字，如 历史、哲学、社会观察、AI 前沿）",
  "source": "{item['source']}",
  "link": "{item['link']}",
  "lang": "{item['lang']}",
  "read_time": "约 X 分钟",
  "intro": "主编导读内容",
  "paragraphs": [{{"zh": "中文段落", "en": "对应英文原段（中文文章留空）"}}],
  "clues": ["延伸线索1", "延伸线索2"]
}}
"""
        try:
            art_data = call_llm(process_prompt)
            articles.append(art_data)
            time.sleep(3)
        except Exception as e:
            print(f"文章处理失败 {item['title']}: {e}")

    vocab = []
    if english_corpus:
        print("第 3 步：正在提取今日 5 个实用词笺...")
        corpus_text = "\n\n".join(english_corpus)
        vocab_prompt = f"""
请从以下今日英文文章中，挑选 5 个最适合中等词汇量读者积累的「外刊高频实用词」（避开冷门学术生僻词和过于基础的初中词，选在人文社科与日常表达中反复出现的好词）。
文章摘录：
{corpus_text}

严格返回 JSON：
{{
  "words": [
    {{
      "word": "单词原形",
      "phonetic": "/音标/",
      "meaning": "在本文语境下最贴切的 1 个中文释义",
      "example_en": "文章中包含该词的一句原句",
      "example_zh": "该原句的中文翻译",
      "source": "所属文章来源名"
    }}
  ]
}}
"""
        try:
            vocab_res = call_llm(vocab_prompt)
            vocab = vocab_res.get("words", [])[:5]
        except Exception as e:
            print(f"词笺提取失败: {e}")

    print("第 4 步：正在保存当期数据与归档...")
    tz_cn = datetime.timezone(datetime.timedelta(hours=8))
    now = datetime.datetime.now(tz_cn)
    date_str = now.strftime("%Y-%m-%d")
    display_date = f"{now.month}月{now.day}日"

    os.makedirs("data/issues", exist_ok=True)
    index_path = "data/index.json"
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            index_data = json.load(f)
    else:
        index_data = []

    existing = [x for x in index_data if x["date"] == date_str]
    issue_no = existing[0]["no"] if existing else f"{len(index_data) + 1:03d}"

    issue_payload = {
        "no": issue_no,
        "date": date_str,
        "display_date": display_date,
        "count": len(articles),
        "articles": articles,
        "vocab": vocab
    }

    with open(f"data/issues/{date_str}.json", "w", encoding="utf-8") as f:
        json.dump(issue_payload, f, ensure_ascii=False, indent=2)

    if not existing:
        index_data.insert(0, {
            "no": issue_no,
            "date": date_str,
            "display_date": display_date,
            "titles": [a["title"] for a in articles]
        })
        with open(index_path, "w", encoding="utf-8") as f:
            json.dump(index_data, f, ensure_ascii=False, indent=2)

    if config.get("tomorrow_note"):
        config["tomorrow_note"] = ""
        with open("config.json", "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)

    print(f"成功出刊 NO.{issue_no} ({date_str})，共 {len(articles)} 篇文章，{len(vocab)} 个词笺。")

if __name__ == "__main__":
    main()
