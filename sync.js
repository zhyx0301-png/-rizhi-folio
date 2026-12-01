'use strict';

const pending = JSON.parse(sessionStorage.getItem('folio_config_sync') || 'null');
const statusText = document.getElementById('status');
const form = document.getElementById('sync-form');
const repo = document.getElementById('repo');
const token = document.getElementById('token');
const fields = ['daily_count', 'ai_frequency', 'sources', 'tomorrow_note', 'taste_preferences'];
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const changed = pending ? fields.filter(key => !same(pending.next[key], pending.base[key])) : [];
const labels = {daily_count: '篇数', ai_frequency: 'AI 频率', sources: '订阅源', tomorrow_note: '明日留言', taste_preferences: '文章偏好'};
document.getElementById('summary').textContent = changed.length
  ? '本次将同步' + changed.map(key => labels[key]).join('、') + '。'
  : '没有待同步的改动。';
form.hidden = !changed.length;
if (location.hostname.endsWith('.github.io')) {
  const owner = location.hostname.split('.')[0];
  repo.value = owner + '/' + (location.pathname.split('/').filter(Boolean)[1] ? location.pathname.split('/')[1] : location.hostname);
}
repo.value = localStorage.getItem('folio_sync_repo') || repo.value;

form.addEventListener('submit', async event => {
  event.preventDefault();
  const submit = document.getElementById('submit');
  submit.disabled = true;
  const headers = {Authorization: 'Bearer ' + token.value.trim(), Accept: 'application/vnd.github+json'};
  token.value = '';
  const endpoint = 'https://api.github.com/repos/' + repo.value.trim() + '/contents/config.json';
  try {
    statusText.textContent = '正在核对仓库配置…';
    const read = await fetch(endpoint, {headers, cache: 'no-store'});
    if (!read.ok) throw new Error('读取失败（HTTP ' + read.status + '），请核对仓库和令牌。');
    const file = await read.json();
    const config = JSON.parse(new TextDecoder().decode(Uint8Array.from(atob(file.content), c => c.charCodeAt(0))));
    for (const key of changed) {
      if (!same(config[key], pending.base[key]) && !same(config[key], pending.next[key])) {
        throw new Error(labels[key] + '已在仓库中更新，请待网站更新后返回核对。');
      }
      config[key] = pending.next[key];
    }
    const bytes = new TextEncoder().encode(JSON.stringify(config, null, 2) + '\n');
    const content = btoa(Array.from(bytes, byte => String.fromCharCode(byte)).join(''));
    const write = await fetch(endpoint, {method: 'PUT', headers: {...headers, 'Content-Type': 'application/json'},
      body: JSON.stringify({message: '更新日知编审设置', sha: file.sha, content})});
    if (!write.ok) throw new Error('写入失败（HTTP ' + write.status + '），请核对写入权限或重新载入最新配置。');
    localStorage.setItem('folio_sync_repo', repo.value.trim());
    localStorage.removeItem('rizhi_v3_editorial');
    localStorage.removeItem('rizhi_v3_tomorrow_note');
    sessionStorage.removeItem('folio_config_sync');
    form.hidden = true;
    statusText.textContent = '出刊配置已更新，下次出刊时生效。';
  } catch (error) {
    statusText.textContent = error.message;
  } finally {
    submit.disabled = false;
  }
});
