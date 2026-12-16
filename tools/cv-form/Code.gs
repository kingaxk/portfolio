/**
 * CV download form – backend for kingakornacka.com (Google Apps Script web app).
 *
 * What it does when someone submits the form on the website:
 *  1. Validates the data (email format, blocks throwaway email domains, required fields, spam trap).
 *  2. Sends a notification to NOTIFY_EMAIL with who downloaded the CV and their answers.
 *  3. Optionally logs the request in a Google Sheet (SHEET_ID).
 *  4. Delivers the CV:
 *       DELIVERY = "download" -> returns a download link to the CV file on Google Drive
 *       DELIVERY = "email"    -> emails the CV as an attachment to the given address
 *                                (this also proves the address really exists and belongs to the person)
 *
 * Settings live in Project Settings › Script properties (not in this file):
 *   CV_FILE_ID    – required. ID of the CV PDF on Google Drive.
 *   NOTIFY_EMAIL  – optional. Default: kingaxkornacka@gmail.com
 *   DELIVERY      – optional. "download" (default) or "email"
 *   SHEET_ID      – optional. ID of a Google Sheet for a log of requests
 *
 * Setup steps (in Polish) are in README.md next to this file.
 */

var DEFAULT_NOTIFY_EMAIL = 'kingaxkornacka@gmail.com';

var SOURCES = [
  'LinkedIn',
  'Recommendation from a friend or colleague',
  'Google search',
  'GitHub',
  'Event or workshop',
  'Other'
];

var DISPOSABLE_DOMAINS = [
  'mailinator.com', '10minutemail.com', 'guerrillamail.com', 'guerrillamail.net', 'sharklasers.com',
  'tempmail.com', 'temp-mail.org', 'tempmail.net', 'yopmail.com', 'trashmail.com', 'getnada.com',
  'dispostable.com', 'maildrop.cc', 'fakeinbox.com', 'throwawaymail.com', 'mintemail.com',
  'emailondeck.com', 'moakt.com', 'tempail.com', 'mohmal.com', 'mailnesia.com', 'spamgourmet.com'
];

var EMAIL_RE = /^[^\s@]+@[^\s@]+\.[a-z]{2,}$/i;

function doPost(e) {
  try {
    var data = JSON.parse((e && e.postData && e.postData.contents) || '{}');
    var props = PropertiesService.getScriptProperties();

    // Spam trap: a hidden field real visitors never fill in
    if (data.website) return json_({ ok: false, error: 'invalid' });

    var email = String(data.email || '').trim().toLowerCase();
    var name = clip_(data.name, 120);
    var source = String(data.source || '');
    var sourceDetails = clip_(data.sourceDetails, 300);
    var project = clip_(data.project, 3000);

    var domain = email.split('@')[1] || '';
    if (!EMAIL_RE.test(email) || email.length > 254) return json_({ ok: false, error: 'email' });
    if (DISPOSABLE_DOMAINS.indexOf(domain) !== -1) return json_({ ok: false, error: 'disposable' });
    if (SOURCES.indexOf(source) === -1) return json_({ ok: false, error: 'source' });
    if (source === 'Other' && !sourceDetails) return json_({ ok: false, error: 'sourceDetails' });
    if (project.length < 10) return json_({ ok: false, error: 'project' });
    if (data.consent !== true) return json_({ ok: false, error: 'consent' });

    // Simple rate limit: one request per email address every 2 minutes
    var cache = CacheService.getScriptCache();
    var key = 'cv_' + Utilities.base64EncodeWebSafe(email);
    if (cache.get(key)) return json_({ ok: false, error: 'rate' });
    cache.put(key, '1', 120);

    var fileId = props.getProperty('CV_FILE_ID');
    if (!fileId) return json_({ ok: false, error: 'config' });
    var delivery = (props.getProperty('DELIVERY') || 'download').toLowerCase();
    var notifyTo = props.getProperty('NOTIFY_EMAIL') || DEFAULT_NOTIFY_EMAIL;
    var when = Utilities.formatDate(new Date(), 'Europe/Warsaw', 'yyyy-MM-dd HH:mm');

    // 1) Notification to Kinga (plain text, so nothing a visitor types can inject HTML)
    MailApp.sendEmail({
      to: notifyTo,
      replyTo: email,
      subject: 'CV pobrane: ' + (name ? name + ' (' + email + ')' : email),
      body:
        'Ktoś pobrał Twoje CV ze strony kingakornacka.com.\n\n' +
        'Kiedy: ' + when + '\n' +
        'E-mail: ' + email + '\n' +
        'Imię / firma: ' + (name || '–') + '\n' +
        'Skąd trafił(a) na stronę: ' + source + (sourceDetails ? ' – ' + sourceDetails : '') + '\n\n' +
        'Po co CV / potencjalny projekt:\n' + project + '\n\n' +
        'Sposób dostarczenia CV: ' + (delivery === 'email' ? 'wysłane na podany e-mail' : 'link do pobrania') + '\n' +
        'Możesz odpowiedzieć bezpośrednio na tę wiadomość – odpowiedź trafi do tej osoby.'
    });

    // 2) Optional log in a Google Sheet
    var sheetId = props.getProperty('SHEET_ID');
    if (sheetId) {
      var sheet = SpreadsheetApp.openById(sheetId).getSheets()[0];
      if (sheet.getLastRow() === 0) {
        sheet.appendRow(['Date', 'Email', 'Name / company', 'Source', 'Source details', 'Project', 'Delivery']);
      }
      sheet.appendRow([when, email, name, source, sourceDetails, project, delivery].map(safeCell_));
    }

    // 3) Deliver the CV
    if (delivery === 'email') {
      var file = DriveApp.getFileById(fileId);
      MailApp.sendEmail({
        to: email,
        replyTo: notifyTo,
        name: 'Kinga Kornacka',
        subject: 'Kinga Kornacka – CV',
        body:
          'Hi' + (name ? ' ' + name : '') + ',\n\n' +
          'thank you for your interest – my CV is attached.\n' +
          'If you would like to talk about your project, just reply to this email or book a free 30-minute call: ' +
          'https://calendar.app.google/JPUhYfYCmYX7eH3z6\n\n' +
          'Best regards,\nKinga Kornacka\nhttps://kingakornacka.com',
        attachments: [file.getAs(MimeType.PDF).setName('Kinga-Kornacka-CV.pdf')]
      });
      return json_({ ok: true, mode: 'email' });
    }

    return json_({ ok: true, mode: 'download', url: 'https://drive.google.com/uc?export=download&id=' + fileId });
  } catch (err) {
    console.error(err);
    return json_({ ok: false, error: 'server' });
  }
}

// Lets you check in a browser that the web app is deployed
function doGet() {
  return json_({ ok: true, service: 'cv-form' });
}

function json_(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj)).setMimeType(ContentService.MimeType.JSON);
}

function clip_(value, max) {
  return String(value || '').trim().slice(0, max);
}

// Stops spreadsheet formulas from being injected through the form
function safeCell_(value) {
  var s = String(value);
  return /^[=+\-@]/.test(s) ? "'" + s : s;
}

// Run once from the editor to grant permissions and send yourself a test notification
function testSetup() {
  var fake = {
    postData: {
      contents: JSON.stringify({
        email: Session.getActiveUser().getEmail() || DEFAULT_NOTIFY_EMAIL,
        name: 'Test',
        source: 'LinkedIn',
        project: 'Test request from the Apps Script editor',
        consent: true
      })
    }
  };
  Logger.log(doPost(fake).getContent());
}
