import os
import re
import sys
import json
import time
import datetime
from html.parser import HTMLParser
from urllib.parse import urljoin
import feedparser
import requests
import trafilatura

sys.stdout.reconfigure(line_buffering=True)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
KIMI_API_KEY = os.environ.get("KIMI_API_KEY")

GEMINI_BASE = "https://" + "generativelanguage.googleapis.com/v1beta"
KIMI_URL = "https://" + "api.moonshot.cn/v1/chat/completions"

MIN_ARTICLE_CHARS = 800

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    "Referer": "https://www.thepaper.cn/",
    "Connection": "keep-alive",
}


class _LinkExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self._current_href = None
        self._chunks = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() == "a":
            href = dict(attrs).get("href")
            if href:
                self._current_href = href.strip()
                self._chunks = []

    def handle_data(self, data):
        if self._current_href is not None and data:
            self._chunks.append(data)

    def handle_endtag(self, tag):
        if tag.lower() == "a" and self._current_href is not None:
            text = re.sub(r"\s+", " ", " ".join(self._chunks)).strip()
            self.links.append((self._current_href, text))
            self._current_href = None
            self._chunks = []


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
            f"{GEMINI_BASE}/models?key={GEMINI_API_KEY}",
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

    ordered = pro_models + flash_models + lite_models
    return ordered if ordered else clean[:5]


CANDIDATE_MODELS = get_candidate_models()
print(f"Gemini 优先级队列 ({len(CANDIDATE_MODELS)}个): {CANDIDATE_MODELS}")


def call_kimi(prompt, expect_json=True):
    if not KIMI_API_KEY:
        raise RuntimeError("未配置 KIMI_API_KEY，无法使用 Kimi 兜底")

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
            print("正在调用 Kimi 兜底模型 (kimi-k3.1-pro)...")
            resp = requests.post(KIMI_URL, headers=headers, json=payload, timeout=240)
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

    last_err = None
    for model in list(CANDIDATE_MODELS):
        url = f"{GEMINI_BASE}/{model}:generateContent?key={GEMINI_API_KEY}"
        for attempt in range(2):
            try:
                resp = requests.post(url, json=payload, timeout=240)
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

    print(f"Gemini 所有模型均不可用（最后错误: {last_err}），自动切换 Kimi 兜底...")
    return call_kimi(prompt, expect_json=expect_json)


def load_seen_articles(issues_dir="data/issues", current_date=None):
    seen_links = set()
    seen_titles = set()
    if not os.path.isdir(issues_dir):
        return seen_links, seen_titles
    for fname in os.listdir(issues_dir):
        if not fname.endswith(".json"):
            continue
        if current_date and fname == f"{current_date}.json":
            continue
        path = os.path.join(issues_dir, fname)
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for art in data.get("articles", []):
                link = (art.get("link") or "").strip()
                title = (art.get("title") or "").strip()
                orig_title = (art.get("orig_title") or "").strip()
                if link:
                    seen_links.add(link)
                if title:
                    seen_titles.add(title)
                if orig_title:
                    seen_titles.add(orig_title)
        except Exception:
            continue
    return seen_links, seen_titles


def fetch_thepaper_entries(src_url, limit=15):
    """针对澎湃频道/页面进行直连提取，失败时返回空列表但不中断全局抓取。"""
    candidate_urls = []
    if src_url and "rsshub.app" not in src_url:
        candidate_urls.append(src_url)
    candidate_urls.extend([
        "[https://www.thepaper.cn/channel_25950](https://www.thepaper.cn/channel_25950)",
        "[https://m.thepaper.cn/channel_25950](https://m.thepaper.cn/channel_25950)",
        "[https://www.thepaper.cn/](https://www.thepaper.cn/)",
    ])

    session = requests.Session()
    session.headers.update(DEFAULT_HEADERS)

    for target in candidate_urls:
        try:
            resp = session.get(target, timeout=20)
            resp.raise_for_status()
            html_text = resp.text

            if "<rss" in html_text[:400].lower() or "<feed" in html_text[:400].lower():
                feed = feedparser.parse(resp.content)
                entries = []
                for e in feed.entries[:limit]:
                    t = (e.get("title") or "").strip()
                    l = (e.get("link") or "").strip()
                    if t and l:
                        entries.append({
                            "title": t,
                            "link": l,
                            "summary": (e.get("summary") or "")[:400]
                        })
                if entries:
                    return entries

            parser = _LinkExtractor()
            parser.feed(html_text)
            found = []
            seen_href = set()

            for href, title in parser.links:
                if not title or len(title) < 6 or len(title) > 120:
                    continue
                if "newsDetail_forward_" in href or re.search(r"/newsDetail_\d+", href):
                    full_link = urljoin(target, href)
                    if full_link in seen_href:
                        continue
                    seen_href.add(full_link)
                    found.append({
                        "title": title,
                        "link": full_link,
                        "summary": title[:400]
                    })
                    if len(found) >= limit:
                        break

            if not found:
                for match in re.finditer(r"newsDetail_forward_(\d+)", html_text):
                    cid = match.group(1)
                    full_link = f"[https://www.thepaper.cn/newsDetail_forward](https://www.thepaper.cn/newsDetail_forward)_{cid}"
                    if full_link in seen_href:
                        continue
                    seen_href.add(full_link)
                    found.append({
                        "title": f"澎湃文章 {cid}",
                        "link": full_link,
                        "summary": ""
                    })
                    if len(found) >= limit:
                        break

            if found:
                return found
        except Exception as e:
            print(f"    · 尝试 {target} 未成功: {e}")
            continue

    return []


def fetch_candidates(sources, per_source_limit=15, current_date=None):
    print("正在抓取 RSS / 订阅源...")
    seen_links, seen_titles = load_seen_articles(current_date=current_date)
    candidates = []
    for src in sources:
        src_name = src.get("name", "未命名源")
        if not src.get("enabled", True):
            print(f"  - [{src_name}] 已禁用，跳过")
            continue
        try:
            is_thepaper = ("澎湃" in src_name) or ("thepaper" in (src.get("url") or "").lower())
            if is_thepaper:
                raw_items = fetch_thepaper_entries(src.get("url", ""), limit=per_source_limit)
                added = 0
                skipped_dup = 0
                for item in raw_items:
                    title = item["title"].strip()
                    link = item["link"].strip()
                    if (link and link in seen_links) or (title and title in seen_titles):
                        skipped_dup += 1
                        continue
                    candidates.append({
                        "source": src_name,
                        "lang": src.get("lang", "zh"),
                        "category": src.get("category", "历史与社会"),
                        "title": title,
                        "link": link,
                        "summary": item.get("summary", "")[:400]
                    })
                    added += 1
                if skipped_dup > 0:
                    print(f"  - [{src_name}] 抓取 {len(raw_items)} 条，新增 {added} 条（跳过往期重复 {skipped_dup} 条）")
                else:
                    print(f"  - [{src_name}] 抓取 {len(raw_items)} 条，新增 {added} 条")
                continue

            resp = requests.get(src["url"], timeout=20, headers=DEFAULT_HEADERS)
            resp.raise_for_status()
            feed = feedparser.parse(resp.content)
            raw_entries = feed.entries[:per_source_limit]
            added = 0
            skipped_dup = 0
            for entry in raw_entries:
                title = (entry.get("title") or "").strip()
                link = (entry.get("link") or "").strip()
                if (link and link in seen_links) or (title and title in seen_titles):
                    skipped_dup += 1
                    continue
                candidates.append({
                    "source": src_name,
                    "lang": src.get("lang", "en"),
                    "category": src.get("category", "通识"),
                    "title": title,
                    "link": link,
                    "summary": (entry.get("summary") or "")[:400]
                })
                added += 1
            if skipped_dup > 0:
                print(f"  - [{src_name}] 抓取 {len(raw_entries)} 条，新增 {added} 条（跳过往期重复 {skipped_dup} 条）")
            else:
                print(f"  - [{src_name}] 抓取 {len(raw_entries)} 条，新增 {added} 条")
        except Exception as e:
            print(f"  - [{src_name}] 抓取失败: {e}")
    print(f"共抓取到 {len(candidates)} 篇候选文章")
    return candidates


def extract_full_text(url, min_chars=MIN_ARTICLE_CHARS):
    """提取全文；若正文过短（疑似残缺短文或摘要页），返回 None。"""
    text = None
    try:
        downloaded = trafilatura.fetch_url(url)
        if downloaded:
            extracted = trafilatura.extract(downloaded, include_comments=False, include_tables=False)
            if extracted and len(extracted.strip()) >= min_chars:
                return extracted.strip()[:12000]
            if extracted and len(extracted.strip()) > len(text or ""):
                text = extracted.strip()
    except Exception as e:
        print(f"正文提取失败 {url}: {e}")

    try:
        resp = requests.get(url, timeout=20, headers=DEFAULT_HEADERS)
        resp.raise_for_status()
        extracted = trafilatura.extract(resp.text, include_comments=False, include_tables=False)
        if extracted and len(extracted.strip()) >= min_chars:
            return extracted.strip()[:12000]
        if extracted and len(extracted.strip()) > len(text or ""):
            text = extracted.strip()
    except Exception as e:
        print(f"带请求头抓取正文失败 {url}: {e}")

    actual_len = len(text or "")
    print(f"正文长度不足 {min_chars} 字（实际 {actual_len} 字），判定为残缺或过短条目并跳过：{url}")
    return None


def main():
    with open("config.json", "r", encoding="utf-8") as f:
        config = json.load(f)

    tz_cn = datetime.timezone(datetime.timedelta(hours=8))
    now = datetime.datetime.now(tz_cn)
    date_str = now.strftime("%Y-%m-%d")
    display_date = f"{now.month}月{now.day}日"

    candidates = fetch_candidates(config["sources"], per_source_limit=15, current_date=date_str)
    if not candidates:
        raise RuntimeError("未能抓取到任何候选文章")

    print("第 1 步：正在选稿...")
    ai_freq_map = {
        "off": "彻底不选 AI 或科技类文章",
        "occasional": "AI 前沿文章仅在遇到极具洞察力、对个人工作思考有实用价值时才选最多 1 篇，否则优先从历史、地理、哲学、社会、文学中选稿",
        "daily": "尽量包含 1 篇 AI 前沿与实用思考文章，其余篇目优先从历史、地理、哲学、社会、文学中选稿"
    }
    select_prompt = f"""
你是《日知 · The Folio》的主编。请从以下候选文章列表中，选出最值得深度阅读的 {config['daily_count']} 篇文章（仅返回 JSON 格式的索引列表，如 [0, 3, 7]）。
【固定选稿守则】：{config.get('editor_rules', '')}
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
        print(f"第 2 步 ({count}/{len(indices)})：正在抓取并精翻《{item['title']}》（来源：{item['source']}）...")
        raw_text = extract_full_text(item["link"], min_chars=MIN_ARTICLE_CHARS)
        if not raw_text:
            print(f"跳过残缺/过短文章：《{item['title']}》")
            continue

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
  "category": "学科标签（2-4字，如 历史、地理、哲学、社会、文学、AI 前沿）",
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
            art_data["orig_title"] = item["title"]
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
    os.makedirs("data/issues", exist_ok=True)
    index_path = "data/index.json"
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            index_data = json.load(f)
    else:
        index_data = []

    dedup_by_date = {}
    for item in index_data:
        d = item.get("date")
        if d and d != date_str and d not in dedup_by_date:
            dedup_by_date[d] = item

    sorted_prev = sorted(dedup_by_date.values(), key=lambda x: x.get("date", ""), reverse=True)
    today_entry = {
        "no": f"{len(sorted_prev) + 1:03d}",
        "date": date_str,
        "display_date": display_date,
        "titles": [a["title"] for a in articles]
    }

    issue_payload = {
        "no": today_entry["no"],
        "date": date_str,
        "display_date": display_date,
        "count": len(articles),
        "articles": articles,
        "vocab": vocab
    }

    with open(f"data/issues/{date_str}.json", "w", encoding="utf-8") as f:
        json.dump(issue_payload, f, ensure_ascii=False, indent=2)

    new_index_data = [today_entry] + sorted_prev
    for idx_pos, entry in enumerate(reversed(new_index_data), 1):
        entry["no"] = f"{idx_pos:03d}"
        issue_file = f"data/issues/{entry['date']}.json"
        if os.path.exists(issue_file):
            try:
                with open(issue_file, "r", encoding="utf-8") as f:
                    issue_obj = json.load(f)
                issue_obj["no"] = entry["no"]
                with open(issue_file, "w", encoding="utf-8") as f:
                    json.dump(issue_obj, f, ensure_ascii=False, indent=2)
            except Exception:
                pass

    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(new_index_data, f, ensure_ascii=False, indent=2)

    if config.get("tomorrow_note"):
        config["tomorrow_note"] = ""
        with open("config.json", "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)

    print(f"成功出刊 NO.{today_entry['no']} ({date_str})，共 {len(articles)} 篇文章，{len(vocab)} 个词笺。")


if __name__ == "__main__":
    main()
