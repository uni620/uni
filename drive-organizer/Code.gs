/**
 * ドライブ整理ツール（ルールで判断する版／外部AIは使いません）
 *
 * 使い方：スプレッドシートの「ドライブ整理」メニューから
 *   ① ドライブを調べる          … 一覧とサマリーを作るだけ。ファイルは一切動かしません
 *   ② チェックした行を実行      … 「実行」にチェックした行だけ、移動・名前変更します
 *   ③ 直前の実行を元に戻す      … ②でやったことを、元の場所・元の名前に戻します
 *
 * このツールは「削除」をしません（ゴミ箱にも入れません）。
 */

// ===== 設定（ここだけ変えればOK） =====
const CONFIG = {
  // 自動で振り分けるときの親フォルダ名（マイドライブ直下に作られます）
  SORTED_FOLDER: '整理済み',
  // この種類は、さらに「作成年」のフォルダに分けます（例：整理済み/画像/2024）
  YEAR_SUBFOLDER_CATEGORIES: ['画像', '動画'],
  // false: 「ルール」シートのキーワード振り分けも、マイドライブ直下のファイルだけに使う
  // true : フォルダの中にあるファイルにもキーワード振り分けを使う
  RULES_APPLY_TO_ALL_FILES: false,
  // 何年以上更新されていなければ「古いファイル」として数えるか（サマリー用）
  OLD_YEARS: 1,
  // Apps Script の実行時間上限（6分）より少し手前で止める
  TIME_LIMIT_MS: 5 * 60 * 1000,
};

// ===== ここから下は、基本的に触らなくて大丈夫です =====
const MY_DRIVE = 'マイドライブ';
const SHEET = { LIST: '一覧', SUMMARY: 'サマリー', RULES: 'ルール', LOG: '履歴' };
const HEADERS = ['実行', '状態', 'ファイル名', '種類', '今の場所', '最終更新', 'サイズ(KB)',
  '提案：移動先', '提案：新しい名前', '判断の理由', 'ファイルID', 'URL'];
const COL = { RUN: 1, STATUS: 2, NAME: 3, TYPE: 4, PATH: 5, UPDATED: 6, SIZE: 7,
  DEST: 8, NEWNAME: 9, REASON: 10, ID: 11, URL: 12 };
const LOG_HEADERS = ['実行ID', 'ファイルID', '元の名前', '新しい名前', '元のフォルダID', '新しいフォルダID', '取り消し'];
const RULE_HEADERS = ['有効', 'キーワード（ファイル名に含まれる文字）', '移動先（マイドライブからの場所。/ で区切る）', 'メモ'];

// 種類の判定ルール（上から順に判定）
const CATEGORY_RULES = [
  { cat: '表計算', mimes: ['application/vnd.google-apps.spreadsheet', 'text/csv', 'text/tab-separated-values'],
    mimeIncludes: ['spreadsheetml', 'ms-excel'], exts: ['xls', 'xlsx', 'csv', 'tsv', 'numbers'] },
  { cat: 'プレゼン', mimes: ['application/vnd.google-apps.presentation'],
    mimeIncludes: ['presentationml', 'ms-powerpoint'], exts: ['ppt', 'pptx', 'key'] },
  { cat: '文書', mimes: ['application/vnd.google-apps.document', 'application/pdf', 'text/plain',
      'application/msword', 'application/rtf', 'text/markdown'],
    mimeIncludes: ['wordprocessingml'], exts: ['pdf', 'doc', 'docx', 'txt', 'md', 'rtf', 'pages'] },
  { cat: 'フォーム', mimes: ['application/vnd.google-apps.form'] },
  { cat: '画像', mimePrefix: 'image/', mimes: ['application/vnd.google-apps.drawing'],
    exts: ['jpg', 'jpeg', 'png', 'gif', 'heic', 'webp', 'bmp', 'svg'] },
  { cat: '動画', mimePrefix: 'video/', exts: ['mp4', 'mov', 'avi', 'mkv', 'webm'] },
  { cat: '音声', mimePrefix: 'audio/', exts: ['mp3', 'm4a', 'wav', 'aac', 'flac'] },
  { cat: '圧縮ファイル', mimes: ['application/zip', 'application/x-zip-compressed', 'application/x-rar-compressed',
      'application/x-7z-compressed', 'application/gzip', 'application/x-tar'], exts: ['zip', 'rar', '7z', 'gz', 'tar'] },
];

const UNTITLED_RE = /^(無題の|名称未設定|untitled)/i;
const COPY_RE = /^copy of |^コピー ～|の?コピー(\s*\(\d+\))?(\.[^.]+)?$|\s\(\d+\)(\.[^.]+)?$/i;

// ================= メニュー =================
function onOpen() {
  SpreadsheetApp.getUi().createMenu('ドライブ整理')
    .addItem('① ドライブを調べる（何も動かしません）', 'scanDrive')
    .addItem('② チェックした行を実行', 'executeChecked')
    .addSeparator()
    .addItem('③ 直前の実行を元に戻す', 'undoLast')
    .addToUi();
}

// ================= ① 調べる =================
function scanDrive() {
  const ss = SpreadsheetApp.getActive();
  const ui = SpreadsheetApp.getUi();
  const tz = Session.getScriptTimeZone();
  const start = Date.now();
  const rules = readRules_(ss);
  const root = DriveApp.getRootFolder();
  const rootId = root.getId();
  const pathCache = {};
  pathCache[rootId] = MY_DRIVE;
  const selfId = ss.getId();

  const infos = [];
  let stoppedEarly = false;
  const it = DriveApp.searchFiles("'me' in owners and trashed = false");
  while (it.hasNext()) {
    if (Date.now() - start > CONFIG.TIME_LIMIT_MS) { stoppedEarly = true; break; }
    const f = it.next();
    if (f.getId() === selfId) continue; // このスプレッドシート自身は対象外
    const parents = f.getParents();
    const parent = parents.hasNext() ? parents.next() : null;
    const parentPath = parent ? folderPath_(parent, pathCache, rootId) : '(場所不明)';
    infos.push({
      id: f.getId(),
      name: f.getName(),
      mime: f.getMimeType(),
      size: f.getSize(),
      created: f.getDateCreated(),
      updated: f.getLastUpdated(),
      url: f.getUrl(),
      parentPath: parentPath,
      inRoot: !!parent && parent.getId() === rootId,
    });
  }

  const dupCounts = countDuplicates_(infos);
  const withChange = [];
  const noChange = [];
  infos.forEach(function (info) {
    info.cat = categorize(info.mime, info.name);
    const p = propose(info, rules, dupCounts, CONFIG, tz);
    const row = [
      p.dest || p.newName ? false : '',
      p.dest || p.newName ? '提案あり' : '変更なし',
      info.name, info.cat, info.parentPath,
      Utilities.formatDate(info.updated, tz, 'yyyy-MM-dd'),
      Math.round(info.size / 1024),
      p.dest, p.newName, p.reasons.join(' / '), info.id, info.url,
    ];
    (p.dest || p.newName ? withChange : noChange).push(row);
  });

  writeList_(ss, withChange, noChange);
  writeSummary_(ss, infos, dupCounts, withChange.length, tz, stoppedEarly);
  ss.setActiveSheet(ss.getSheetByName(SHEET.SUMMARY));

  ui.alert('調べ終わりました',
    'ファイル ' + infos.length + ' 件を調べました（まだ何も動かしていません）。\n' +
    '整理の提案があるのは ' + withChange.length + ' 件です。\n\n' +
    '次の手順：\n' +
    '1.「サマリー」シートで全体像を見る\n' +
    '2.「一覧」シートで提案を確認し、OKな行の「実行」にチェック\n' +
    '  （移動先・新しい名前は書き換えてもOK）\n' +
    '3. メニュー「② チェックした行を実行」' +
    (stoppedEarly ? '\n\n※時間切れのため途中までです。もう一度「①」を実行してください。' : ''),
    ui.ButtonSet.OK);
}

// ================= ② 実行 =================
function executeChecked() {
  const ss = SpreadsheetApp.getActive();
  const ui = SpreadsheetApp.getUi();
  const sh = ss.getSheetByName(SHEET.LIST);
  if (!sh || sh.getLastRow() < 2) { ui.alert('先に「① ドライブを調べる」を実行してください。'); return; }

  const data = sh.getRange(2, 1, sh.getLastRow() - 1, HEADERS.length).getValues();
  const targets = [];
  data.forEach(function (r, i) {
    if (r[COL.RUN - 1] === true && r[COL.STATUS - 1] !== '完了') targets.push({ r: r, rowNum: i + 2 });
  });
  if (targets.length === 0) { ui.alert('「実行」にチェックが入った行がありません。'); return; }

  const ok = ui.alert('確認',
    targets.length + ' 件を移動・名前変更します。よろしいですか？\n（削除はしません。「③ 直前の実行を元に戻す」で戻せます）',
    ui.ButtonSet.OK_CANCEL);
  if (ok !== ui.Button.OK) return;

  const tz = Session.getScriptTimeZone();
  // 「実行_」を付けるのは、シートが日付に自動変換しないようにするため
  const runId = '実行_' + Utilities.formatDate(new Date(), tz, 'yyyyMMdd_HHmmss');
  const log = getOrCreateSheet_(ss, SHEET.LOG, LOG_HEADERS);
  const root = DriveApp.getRootFolder();
  const folderCache = {};
  const start = Date.now();
  let done = 0, failed = 0, stoppedEarly = false;

  for (let k = 0; k < targets.length; k++) {
    if (Date.now() - start > CONFIG.TIME_LIMIT_MS) { stoppedEarly = true; break; }
    const r = targets[k].r, rowNum = targets[k].rowNum;
    let file = null, oldName = '', oldParentId = '', newParentId = '', changed = false;
    try {
      file = DriveApp.getFileById(String(r[COL.ID - 1]));
      const parents = file.getParents();
      oldParentId = parents.hasNext() ? parents.next().getId() : root.getId();
      newParentId = oldParentId;
      oldName = file.getName();
      const destPath = String(r[COL.DEST - 1] || '').trim();
      const newName = String(r[COL.NEWNAME - 1] || '').trim();

      if (destPath) {
        const folder = ensureFolderPath_(destPath, root, folderCache);
        if (folder.getId() !== oldParentId) {
          file.moveTo(folder);
          newParentId = folder.getId();
          changed = true;
        }
      }
      if (newName && newName !== oldName) {
        file.setName(newName);
        changed = true;
      }
      sh.getRange(rowNum, COL.STATUS).setValue('完了');
      done++;
    } catch (e) {
      sh.getRange(rowNum, COL.STATUS).setValue('失敗: ' + e.message);
      failed++;
    } finally {
      // 途中で失敗しても、実際に変わった分は必ず記録する（元に戻せるように）
      if (changed) log.appendRow([runId, file.getId(), oldName, file.getName(), oldParentId, newParentId, '']);
    }
  }

  ui.alert('実行しました',
    '成功：' + done + ' 件　失敗：' + failed + ' 件\n' +
    (failed ? '失敗した行は「一覧」の「状態」に理由が書いてあります。\n' : '') +
    (stoppedEarly ? '※時間切れのため途中で止めました。もう一度「②」を実行すると続きから進みます。\n' : '') +
    '\n元に戻したいときは「③ 直前の実行を元に戻す」を使ってください。',
    ui.ButtonSet.OK);
}

// ================= ③ 元に戻す =================
function undoLast() {
  const ss = SpreadsheetApp.getActive();
  const ui = SpreadsheetApp.getUi();
  const log = ss.getSheetByName(SHEET.LOG);
  if (!log || log.getLastRow() < 2) { ui.alert('元に戻せる記録がありません。'); return; }

  const data = log.getRange(2, 1, log.getLastRow() - 1, LOG_HEADERS.length).getValues();
  let lastRunId = '';
  data.forEach(function (r) { if (!r[6] && String(r[0]) > lastRunId) lastRunId = String(r[0]); });
  if (!lastRunId) { ui.alert('元に戻せる記録がありません（すべて取り消し済みです）。'); return; }

  const rows = [];
  data.forEach(function (r, i) { if (String(r[0]) === lastRunId && !r[6]) rows.push({ r: r, rowNum: i + 2 }); });
  const ok = ui.alert('確認', lastRunId + ' に実行した ' + rows.length + ' 件を元に戻します。よろしいですか？', ui.ButtonSet.OK_CANCEL);
  if (ok !== ui.Button.OK) return;

  const tz = Session.getScriptTimeZone();
  let done = 0, failed = 0;
  rows.reverse().forEach(function (x) {
    const r = x.r;
    try {
      const file = DriveApp.getFileById(String(r[1]));
      if (r[4] && r[4] !== r[5]) file.moveTo(DriveApp.getFolderById(String(r[4])));
      if (r[2] && file.getName() !== r[2]) file.setName(String(r[2]));
      log.getRange(x.rowNum, 7).setValue('取り消し済み ' + Utilities.formatDate(new Date(), tz, 'yyyy-MM-dd HH:mm'));
      done++;
    } catch (e) {
      failed++; // 取り消し欄は空のまま → もう一度「③」で再挑戦できる
    }
  });
  ui.alert('元に戻しました',
    '成功：' + done + ' 件　失敗：' + failed + ' 件\n' +
    '※作られたフォルダ（空になったもの）はそのまま残ります。不要なら手で消してください。\n' +
    '最新の状態を見るには、もう一度「① ドライブを調べる」を実行してください。',
    ui.ButtonSet.OK);
}

// ================= 判断ロジック（純粋な関数） =================

/** ファイルの種類（日本語カテゴリ）を判定する */
function categorize(mime, name) {
  const m = String(mime || '').toLowerCase();
  const match = String(name || '').match(/\.([^.]+)$/);
  const ext = match ? match[1].toLowerCase() : '';
  for (let i = 0; i < CATEGORY_RULES.length; i++) {
    const rule = CATEGORY_RULES[i];
    if (rule.mimes && rule.mimes.indexOf(m) >= 0) return rule.cat;
    if (rule.mimePrefix && m.indexOf(rule.mimePrefix) === 0) return rule.cat;
    if (rule.mimeIncludes && rule.mimeIncludes.some(function (s) { return m.indexOf(s) >= 0; })) return rule.cat;
  }
  // MIMEで決まらないときは拡張子で判定
  for (let i = 0; i < CATEGORY_RULES.length; i++) {
    if (ext && CATEGORY_RULES[i].exts && CATEGORY_RULES[i].exts.indexOf(ext) >= 0) return CATEGORY_RULES[i].cat;
  }
  return 'その他';
}

/** 重複判定用のキー（同じ名前・同じ種類・同じサイズ） */
function dupKey(info) {
  return String(info.name).toLowerCase() + '|' + info.mime + '|' + info.size;
}

function countDuplicates_(infos) {
  const counts = {};
  infos.forEach(function (info) {
    if (UNTITLED_RE.test(info.name)) return; // 「無題」同士は重複扱いしない
    const k = dupKey(info);
    counts[k] = (counts[k] || 0) + 1;
  });
  return counts;
}

/**
 * 1ファイルに対する整理案を作る。
 * 戻り値：{ dest: 移動先パス or '', newName: 新しい名前 or '', reasons: [理由...] }
 */
function propose(info, rules, dupCounts, cfg, tz) {
  const reasons = [];
  let dest = '';
  let newName = '';
  const current = stripMyDrive(info.parentPath);

  // 1) 移動先
  const rule = (info.inRoot || cfg.RULES_APPLY_TO_ALL_FILES) ? findRule(info.name, rules) : null;
  if (rule) {
    dest = stripMyDrive(rule.path);
    reasons.push('ルール「' + rule.keyword + '」に一致');
  } else if (info.inRoot) {
    dest = cfg.SORTED_FOLDER + '/' + info.cat;
    if (cfg.YEAR_SUBFOLDER_CATEGORIES.indexOf(info.cat) >= 0) {
      dest += '/' + Utilities.formatDate(info.created, tz, 'yyyy');
    }
    reasons.push('マイドライブ直下にある「' + info.cat + '」なので種類別フォルダへ');
  }
  if (dest && dest === current) dest = '';

  // 2) 名前
  if (UNTITLED_RE.test(info.name)) {
    const m = info.name.match(/(\.[A-Za-z0-9]{1,5})$/);
    newName = info.cat + '_' + Utilities.formatDate(info.created, tz, 'yyyy-MM-dd_HHmm') + (m ? m[1] : '');
    reasons.push('名前が「無題」なので作成日時の名前を提案（中身を見て付け直すのがおすすめ）');
  }

  // 3) 注意（動かさないが知らせる）
  if (COPY_RE.test(info.name)) reasons.push('「コピー」「(1)」などが付いた名前：元ファイルと重複しているかも');
  const n = dupCounts[dupKey(info)] || 0;
  if (n >= 2) reasons.push('同じ名前・サイズのファイルが全部で ' + n + ' 個（重複の可能性。削除は手動で）');

  return { dest: dest, newName: newName, reasons: reasons };
}

function findRule(name, rules) {
  const lower = String(name).toLowerCase();
  for (let i = 0; i < rules.length; i++) {
    if (lower.indexOf(rules[i].keyword.toLowerCase()) >= 0) return rules[i];
  }
  return null;
}

/** 「マイドライブ/a/b」→「a/b」、「/a/b/」→「a/b」 */
function stripMyDrive(path) {
  let p = String(path || '').trim().replace(/^\/+|\/+$/g, '');
  if (p === MY_DRIVE) return '';
  if (p.indexOf(MY_DRIVE + '/') === 0) p = p.slice(MY_DRIVE.length + 1);
  return p;
}

// ================= Drive・シートの補助 =================

function folderPath_(folder, cache, rootId) {
  const id = folder.getId();
  if (cache[id]) return cache[id];
  const parents = folder.getParents();
  const prefix = parents.hasNext() ? folderPath_(parents.next(), cache, rootId) : (id === rootId ? '' : '(共有/不明)');
  cache[id] = prefix ? prefix + '/' + folder.getName() : folder.getName();
  return cache[id];
}

/** 「a/b/c」のフォルダをマイドライブ内に（なければ作って）返す */
function ensureFolderPath_(path, root, cache) {
  const clean = stripMyDrive(path);
  if (!clean) return root;
  if (cache[clean]) return cache[clean];
  let current = root;
  let soFar = '';
  clean.split('/').forEach(function (seg) {
    seg = seg.trim();
    if (!seg) return;
    soFar = soFar ? soFar + '/' + seg : seg;
    if (cache[soFar]) { current = cache[soFar]; return; }
    const found = current.getFoldersByName(seg);
    current = found.hasNext() ? found.next() : current.createFolder(seg);
    cache[soFar] = current;
  });
  return current;
}

function readRules_(ss) {
  let sh = ss.getSheetByName(SHEET.RULES);
  if (!sh) {
    sh = getOrCreateSheet_(ss, SHEET.RULES, RULE_HEADERS);
    sh.getRange(2, 1, 3, 4).setValues([
      [false, '請求書', 'お金/請求書', '例：使うときは「有効」にチェック'],
      [false, '領収書', 'お金/領収書', '例'],
      [false, '履歴書', '仕事/履歴書', '例'],
    ]);
    sh.getRange(2, 1, 3, 1).insertCheckboxes();
    sh.setColumnWidth(2, 260); sh.setColumnWidth(3, 320); sh.setColumnWidth(4, 260);
  }
  if (sh.getLastRow() < 2) return [];
  return sh.getRange(2, 1, sh.getLastRow() - 1, 3).getValues()
    .filter(function (r) { return r[0] === true && String(r[1]).trim() && String(r[2]).trim(); })
    .map(function (r) { return { keyword: String(r[1]).trim(), path: String(r[2]).trim() }; });
}

function getOrCreateSheet_(ss, name, headers) {
  let sh = ss.getSheetByName(name);
  if (!sh) {
    sh = ss.insertSheet(name);
    sh.getRange(1, 1, 1, headers.length).setValues([headers]).setFontWeight('bold');
    sh.setFrozenRows(1);
  }
  return sh;
}

function writeList_(ss, withChange, noChange) {
  let sh = ss.getSheetByName(SHEET.LIST);
  if (!sh) sh = ss.insertSheet(SHEET.LIST);
  sh.clear();
  sh.getRange(1, 1, sh.getMaxRows(), 1).clearDataValidations();
  sh.getRange(1, 1, 1, HEADERS.length).setValues([HEADERS]).setFontWeight('bold').setBackground('#e8f0fe');
  sh.setFrozenRows(1);
  const rows = withChange.concat(noChange);
  if (rows.length) {
    // ファイル名などが数式や日付に勝手に変換されないよう「書式なしテキスト」にする
    [COL.NAME, COL.PATH, COL.DEST, COL.NEWNAME].forEach(function (c) {
      sh.getRange(2, c, rows.length, 1).setNumberFormat('@');
    });
    sh.getRange(2, 1, rows.length, HEADERS.length).setValues(rows);
  }
  if (withChange.length) sh.getRange(2, COL.RUN, withChange.length, 1).insertCheckboxes();
  [50, 80, 300, 90, 260, 90, 80, 240, 240, 420, 120, 120].forEach(function (w, i) { sh.setColumnWidth(i + 1, w); });
}

function writeSummary_(ss, infos, dupCounts, proposalCount, tz, stoppedEarly) {
  let sh = ss.getSheetByName(SHEET.SUMMARY);
  if (!sh) sh = ss.insertSheet(SHEET.SUMMARY, 0);
  sh.clear();

  const now = new Date();
  const oldLimit = new Date(now.getTime() - CONFIG.OLD_YEARS * 365 * 24 * 3600 * 1000);
  const byCat = {}, byFolder = {};
  let root = 0, untitled = 0, copies = 0, old = 0, bytes = 0, dupFiles = 0;
  infos.forEach(function (i) {
    byCat[i.cat] = (byCat[i.cat] || 0) + 1;
    byFolder[i.parentPath] = (byFolder[i.parentPath] || 0) + 1;
    if (i.inRoot) root++;
    if (UNTITLED_RE.test(i.name)) untitled++;
    if (COPY_RE.test(i.name)) copies++;
    if (i.updated < oldLimit) old++;
    if ((dupCounts[dupKey(i)] || 0) >= 2) dupFiles++;
    bytes += i.size || 0;
  });

  const rows = [
    ['ドライブの全体像', ''],
    ['調べた日時', Utilities.formatDate(now, tz, 'yyyy-MM-dd HH:mm') + (stoppedEarly ? '（時間切れで途中まで）' : '')],
    ['自分のファイルの数', infos.length],
    ['マイドライブ直下に散らばっている数', root],
    ['名前が「無題」のファイル', untitled],
    ['「コピー」「(1)」付きの名前', copies],
    ['同じ名前・サイズが2つ以上あるファイル', dupFiles],
    [CONFIG.OLD_YEARS + '年以上更新していないファイル', old],
    ['合計サイズ（Googleドキュメント等は0として計算）', (bytes / 1024 / 1024).toFixed(1) + ' MB'],
    ['整理の提案がある件数', proposalCount],
    ['', ''],
    ['種類', '件数'],
  ];
  Object.keys(byCat).sort(function (a, b) { return byCat[b] - byCat[a]; })
    .forEach(function (k) { rows.push([k, byCat[k]]); });
  rows.push(['', ''], ['ファイルが多い場所 TOP10', '件数']);
  Object.keys(byFolder).sort(function (a, b) { return byFolder[b] - byFolder[a]; }).slice(0, 10)
    .forEach(function (k) { rows.push([k, byFolder[k]]); });

  sh.getRange(1, 1, rows.length, 2).setValues(rows);
  sh.getRange(1, 1).setFontWeight('bold').setFontSize(14);
  [12, 14 + Object.keys(byCat).length].forEach(function (r) { sh.getRange(r, 1, 1, 2).setFontWeight('bold').setBackground('#e8f0fe'); });
  sh.setColumnWidth(1, 360); sh.setColumnWidth(2, 220);
}
