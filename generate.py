import os
import re
import sys
import json
import time
import datetime
import hashlib
import tempfile
from pathlib import Path
from email.utils import parsedate_to_datetime
import math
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

MIN_ARTICLE_CHARS = 1500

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


def normalize_json_obj(data):
    """若模型返回的是单元素列表 [{...}]，自动解包为 dict。"""
    if isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict):
        return data[0]
    return data


def parse_json_safe(text):
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return normalize_json_obj(json.loads(text))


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


MODEL_COOLDOWN = {}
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


def retry_after_seconds(response):
    value = response.headers.get("Retry-After", "").strip()
    if value.isdigit():
        return int(value)
    try:
        return max(0, math.ceil(parsedate_to_datetime(value).timestamp() - time.time()))
    except (TypeError, ValueError, OverflowError):
        return 0


def log_gemini_quota(model, response):
    try:
        body = response.json()
    except ValueError:
        body = {}
    error = body.get("error") if isinstance(body, dict) else None
    details = error.get("details") if isinstance(error, dict) else None
    found = False
    for detail in details if isinstance(details, list) else []:
        if not isinstance(detail, dict):
            continue
        kind = detail.get("@type", "")
        if kind == "type.googleapis.com/google.rpc.RetryInfo":
            print(f"{model} Google 建议重试间隔：{detail.get('retryDelay', '未提供')}")
        if kind != "type.googleapis.com/google.rpc.QuotaFailure":
            continue
        for violation in detail.get("violations") or []:
            if not isinstance(violation, dict):
                continue
            quota_id = violation.get("quotaId") or ""
            metric = violation.get("quotaMetric") or ""
            name = re.sub(r"[^a-z0-9]", "", (quota_id + " " + metric).lower())
            period = "每日" if "perday" in name else "每分钟" if "perminute" in name else ""
            unit = "token 数" if "token" in name else "请求数" if "request" in name else ""
            label = period + unit if period else "限额周期未知"
            limit = violation.get("quotaValue", "未提供")
            print(f"{model} 配额原因：{label}；限额值={limit}；quotaId={quota_id or '未提供'}；指标={metric or '未提供'}")
            found = True
    if not found:
        print(f"{model} 配额原因未知（响应中无具体配额条目）")


def request_gemini(model, payload):
    url = f"{GEMINI_BASE}/{model}:generateContent"
    preferred = ("pro" in model.split("/")[-1].split("-") or
                 re.fullmatch(r"models/gemini-3\.[5-8]-flash(?:-preview(?:-[\w-]+)?)?", model))
    delays = (5, 15) if preferred else ()
    for attempt in range(len(delays) + 1):
        response = requests.post(url, headers={"x-goog-api-key": GEMINI_API_KEY},
                                 json=payload, timeout=(10, 240))
        if response.status_code != 503 or attempt == len(delays):
            return response
        delay = max(delays[attempt], retry_after_seconds(response))
        print(f"{model} 返回 503，{delay} 秒后重试同一模型（第 {attempt + 1}/2 次重试）")
        time.sleep(delay)


def call_llm(prompt, expect_json=True):
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.4}
    }
    if expect_json:
        payload["generationConfig"]["responseMimeType"] = "application/json"

    for model in list(CANDIDATE_MODELS):
        if time.monotonic() < MODEL_COOLDOWN.get(model, 0):
            continue
        try:
            resp = request_gemini(model, payload)
            if resp.status_code == 404:
                CANDIDATE_MODELS.remove(model)
                print(f"{model} 返回 404，本次出刊不再尝试")
                continue
            if resp.status_code == 429 or 500 <= resp.status_code < 600:
                if resp.status_code == 429:
                    log_gemini_quota(model, resp)
                wait = 120 if resp.status_code == 429 else 60
                wait = max(wait, retry_after_seconds(resp))
                MODEL_COOLDOWN[model] = time.monotonic() + wait
                print(f"{model} 返回 {resp.status_code}，暂停 {wait} 秒，立即切换模型")
                continue
            resp.raise_for_status()
            parts = resp.json()["candidates"][0]["content"]["parts"]
            text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
            if not text.strip():
                raise ValueError("模型返回了空内容")
            result = parse_json_safe(text) if expect_json else text
        except Exception as e:
            MODEL_COOLDOWN[model] = time.monotonic() + 60
            print(f"{model} 调用失败（{type(e).__name__}），立即切换模型")
            continue

        print(f"收到有效返回，使用 Gemini 模型：{model}")
        return result

    print("当前无可用 Gemini 模型，尝试已配置的备用服务")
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
        "https://www.thepaper.cn/channel_25950",
        "https://m.thepaper.cn/channel_25950",
        "https://www.thepaper.cn/",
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
                    full_link = f"https://www.thepaper.cn/newsDetail_forward_{cid}"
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
    """提取全文；若正文过短或自然段过少（疑似珍奇柜短图志/摘要页），返回 None。"""
    text = None
    try:
        downloaded = trafilatura.fetch_url(url)
        if downloaded:
            extracted = trafilatura.extract(downloaded, include_comments=False, include_tables=False)
            if extracted:
                text = extracted.strip()
    except Exception as e:
        print(f"正文提取失败 {url}: {e}")

    if not text or len(text) < min_chars:
        try:
            resp = requests.get(url, timeout=20, headers=DEFAULT_HEADERS)
            resp.raise_for_status()
            extracted = trafilatura.extract(resp.text, include_comments=False, include_tables=False)
            if extracted and len(extracted.strip()) > len(text or ""):
                text = extracted.strip()
        except Exception as e:
            print(f"带请求头抓取正文失败 {url}: {e}")

    clean_text = (text or "").strip()
    actual_len = len(clean_text)
    paragraphs = [p for p in clean_text.splitlines() if len(p.strip()) > 30]

    if actual_len < min_chars or len(paragraphs) < 3:
        print(
            f"正文不符合深度长文标准（长度 {actual_len}/{min_chars} 字，有效段落 {len(paragraphs)} 段），"
            f"跳过：{url}"
        )
        return None

    return clean_text


TRANSLATION_CACHE = Path(".folio-translations")


SHORT_PARAGRAPH_CHARS = 600
MAX_PARAGRAPHS_PER_REQUEST = 3


def translation_path(original):
    key = hashlib.sha256(original.encode("utf-8")).hexdigest()
    return TRANSLATION_CACHE / (key + ".json")


def cached_translation(original):
    try:
        saved = json.loads(translation_path(original).read_text(encoding="utf-8"))
        if isinstance(saved, str) and saved.strip():
            return saved
    except (FileNotFoundError, ValueError):
        pass
    return None


def save_translation(original, translation):
    TRANSLATION_CACHE.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=TRANSLATION_CACHE,
                                     delete=False) as temp:
        json.dump(translation, temp, ensure_ascii=False)
    os.replace(temp.name, translation_path(original))


def translate_group(group):
    result = [cached_translation(original) for original in group]
    missing = {str(i + 1): original for i, original in enumerate(group) if result[i] is None}
    answers = {}
    if len(missing) > 1:
        prompt = ("将下列英文逐段完整译为自然、准确的中文，保留人名、数字和引文。"
                  "返回 JSON 对象，以输入中的段号为键，对应一段中文译文为值。"
                  "保留每个段号，不合并段落。\n" + json.dumps(missing, ensure_ascii=False))
        response = call_llm(prompt)
        if isinstance(response, dict):
            answers = response

    # 先保存所有可对应的译文，再补缺段，以便补译中断后仍可续跑。
    for key, original in missing.items():
        value = answers.get(key)
        if isinstance(value, str) and value.strip():
            result[int(key) - 1] = value.strip()
            save_translation(original, value.strip())

    for index, original in enumerate(group):
        if result[index] is not None:
            continue
        prompt = ("请将下面这一段英文完整译为自然、准确的中文，保留人名、数字和引文。"
                  "只返回该段译文。\n\n" + original)
        value = call_llm(prompt, expect_json=False)
        if not isinstance(value, str) or not value.strip():
            raise ValueError("模型返回了空译文")
        result[index] = value.strip()
        save_translation(original, value.strip())
    return [{"en": original, "zh": zh} for original, zh in zip(group, result)]


def prepare_paragraphs(raw_text, lang):
    paragraphs = [line.strip() for line in raw_text.splitlines() if line.strip()]
    if lang != "en":
        return [{"zh": line, "en": ""} for line in paragraphs]

    translated = []
    start = 0
    while start < len(paragraphs):
        end = start + 1
        if len(paragraphs[start]) <= SHORT_PARAGRAPH_CHARS:
            while (end < min(start + MAX_PARAGRAPHS_PER_REQUEST, len(paragraphs))
                   and len(paragraphs[end]) <= SHORT_PARAGRAPH_CHARS):
                end += 1
        print(f"处理英文段落 {start + 1}–{end}/{len(paragraphs)}")
        translated.extend(translate_group(paragraphs[start:end]))
        start = end
    return translated


def main():
    with open("config.json", "r", encoding="utf-8") as f:
        config = json.load(f)

    tz_cn = datetime.timezone(datetime.timedelta(hours=8))
    now = datetime.datetime.now(tz_cn)
    date_str = now.strftime("%Y-%m-%d")
    display_date = f"{now.month}月{now.day}日"

    event_name = os.environ.get("GITHUB_EVENT_NAME", "workflow_dispatch")
    daily_count = config.get("daily_count", 3)
    issue_path = f"data/issues/{date_str}.json"
    previous = {}
    if event_name == "schedule" and os.path.exists(issue_path):
        with open(issue_path, encoding="utf-8") as f:
            previous = json.load(f)
    articles = list(previous.get("articles", []))
    initial_count = len(articles)
    if initial_count >= daily_count:
        print("本期已足额，跳过重复生成。")
        return
    print(f"开始生成 {date_str} 期数，已有 {initial_count} 篇。")
    candidates = fetch_candidates(config["sources"], per_source_limit=15,
                                  current_date=None if previous else date_str)
    if not candidates:
        raise RuntimeError("未能抓取到任何候选文章")

    pool_size = min(len(candidates), daily_count + 5)

    print("第 1 步：正在选稿（含顺延备选池）...")
    ai_freq_map = {
        "off": "彻底不选 AI 或科技类文章",
        "occasional": "AI 前沿文章仅在遇到极具洞察力、对个人工作思考有实用价值时才选最多 1 篇，否则优先从历史、地理、哲学、社会、文学中选稿",
        "daily": "尽量包含 1 篇 AI 前沿与实用思考文章，其余篇目优先从历史、地理、哲学、社会、文学中选稿"
    }
    select_prompt = f"""
你是《日知 · The Folio》的主编。请从以下候选文章列表中，按优先级从高到低选出 {pool_size} 篇最值得深度阅读的长文索引（前 {daily_count} 篇为首选，其余作为遇到短文/残缺稿时的顺延替补）。
【固定选稿守则】：{config.get('editor_rules', '')}
【短篇排除规则】：明确排除简短图志、文物图注、展览预告，以及 The Public Domain Review 中“珍奇柜（Curator's Choice）”这类只有一两段说明的短篇条目，只选有完整论述脉络的深度文章。
【AI 板块频率】：{ai_freq_map.get(config.get('ai_frequency', 'occasional'))}
【读者对主题的偏好】：{json.dumps(config.get("taste_preferences", {}), ensure_ascii=False)}
【读者给今日主编的特别留言（最高优先级）】：{config.get('tomorrow_note') or '无'}

候选列表（JSON）：
{json.dumps([{"idx": i, "source": c["source"], "category": c["category"], "title": c["title"], "summary": c["summary"]} for i, c in enumerate(candidates)], ensure_ascii=False)}

请严格返回 JSON 格式：{{"selected_indices": [整数索引列表]}}
"""
    selected = call_llm(select_prompt)
    raw_indices = selected.get("selected_indices", list(range(pool_size))) if isinstance(selected, dict) else list(range(pool_size))
    indices = []
    for idx in raw_indices + list(range(len(candidates))):
        if isinstance(idx, int) and 0 <= idx < len(candidates) and idx not in indices:
            indices.append(idx)
        if len(indices) >= pool_size + 3:
            break
    print(f"选定文章候选序列: {indices}")

    accepted_links = {a.get("link") for a in articles}

    for idx in indices:
        if len(articles) >= daily_count:
            break
        item = candidates[idx]
        if not item["link"] or item["link"] in accepted_links:
            continue
        if "publicdomainreview.org/collection/" in item["link"].lower():
            print(f"跳过图志短条目：《{item['title']}》")
            continue

        print(f"第 2 步 (已成稿 {len(articles)}/{daily_count})：正在抓取并精翻《{item['title']}》（来源：{item['source']}）...")
        raw_text = extract_full_text(item["link"], min_chars=MIN_ARTICLE_CHARS)
        if not raw_text:
            print(f"跳过残缺/过短文章，顺延下一篇：《{item['title']}》")
            continue

        try:
            paragraphs = prepare_paragraphs(raw_text, item["lang"])
            excerpt = raw_text if len(raw_text) <= 10000 else raw_text[:5000] + "\n…\n" + raw_text[-5000:]
            metadata = call_llm(
                "你是《日知》的中文编辑。请根据标题及正文摘录返回 JSON 对象，包含中文标题 title、"
                "学科 category、两三句导读 intro 和一至两项延伸线索 clues（字符串数组）。\n"
                + item["title"] + "\n" + excerpt
            )
            if not isinstance(metadata, dict):
                raise ValueError("导读格式错误")
            clues = metadata.get("clues")
            articles.append({
                **{k: item[k] for k in ("source", "link", "lang")},
                "orig_title": item["title"], "title": metadata.get("title") or item["title"],
                "category": metadata.get("category") or item["category"],
                "intro": metadata.get("intro") or "",
                "clues": clues if isinstance(clues, list) else [],
                "read_time": f"约 {max(1, round(sum(len(p['zh']) for p in paragraphs) / 450))} 分钟",
                "paragraphs": paragraphs,
            })
            accepted_links.add(item["link"])
            time.sleep(6)
        except Exception as e:
            print(f"文章处理失败 {item['title']}: {e}")

    if len(articles) == initial_count:
        raise RuntimeError("所有候选文章均未通过正文长度或处理校验，本次未出刊。")

    english_corpus = [
        "【来源：" + a["source"] + "】\n" + "\n".join(p["en"] for p in a["paragraphs"] if p.get("en"))[:4000]
        for a in articles if a.get("lang") == "en"
    ]
    vocab = previous.get("vocab", [])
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
            if isinstance(vocab_res, dict):
                vocab = (vocab_res.get("words") or [])[:5]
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

    if len(articles) >= daily_count and config.get("tomorrow_note"):
        config["tomorrow_note"] = ""
        with open("config.json", "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)

    print(f"成功出刊 NO.{today_entry['no']} ({date_str})，共 {len(articles)} 篇文章，{len(vocab)} 个词笺。")


if __name__ == "__main__":
    main()
