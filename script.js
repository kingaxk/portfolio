// Sticky navigation: add a shadow once the page is scrolled
(function () {
  var bar = document.querySelector('.topbar');
  if (!bar) return;
  function update() { bar.classList.toggle('is-scrolled', window.scrollY > 8); }
  window.addEventListener('scroll', update, { passive: true });
  update();
})();

// "Selected work": filters, "show all" and project details dialog
(function () {
  var chips = document.querySelectorAll('.chip[data-filter]');
  var projects = Array.prototype.slice.call(document.querySelectorAll('.project'));
  var showAllWrap = document.querySelector('.show-all-wrap');
  var showAllBtn = document.querySelector('.show-all');
  var filter = 'All';
  var expanded = false;

  function matches(p) {
    return filter === 'All' || p.getAttribute('data-tags').split('|').indexOf(filter) !== -1;
  }

  function render() {
    projects.forEach(function (p) {
      var collapsed = filter === 'All' && !expanded && p.hasAttribute('data-extra');
      p.hidden = !matches(p) || collapsed;
    });
    if (showAllWrap) showAllWrap.hidden = filter !== 'All' || expanded;
  }

  chips.forEach(function (chip) {
    chip.addEventListener('click', function () {
      filter = chip.getAttribute('data-filter');
      chips.forEach(function (c) {
        var active = c === chip;
        c.classList.toggle('is-active', active);
        c.setAttribute('aria-pressed', active ? 'true' : 'false');
      });
      render();
    });
  });

  if (showAllBtn) {
    showAllBtn.addEventListener('click', function () {
      expanded = true;
      render();
    });
  }

  // Details dialog
  var dialog = document.querySelector('.project-dialog');
  if (!dialog || typeof dialog.showModal !== 'function') { render(); return; }

  var dImg = dialog.querySelector('.pd-img');
  var dTag = dialog.querySelector('.pd-tag');
  var dTitle = dialog.querySelector('#pd-title');
  var dGoal = dialog.querySelector('.pd-goal');
  var dEffect = dialog.querySelector('.pd-effect');
  var dCount = dialog.querySelector('.pd-count');
  var current = 0;
  var list = [];

  function show(i) {
    current = (i + list.length) % list.length;
    var p = list[current];
    var img = p.querySelector('.project-img');
    dImg.src = img.getAttribute('data-full');
    dImg.alt = img.alt;
    dTag.textContent = p.getAttribute('data-tags').split('|').join(' · ');
    dTitle.textContent = p.querySelector('.project-open').textContent;
    dGoal.innerHTML = p.querySelector('.goal').innerHTML;
    dEffect.innerHTML = p.querySelector('.effect').innerHTML;
    dCount.textContent = (current + 1) + ' / ' + list.length;
  }

  projects.forEach(function (p) {
    p.querySelector('.project-open').addEventListener('click', function () {
      list = projects.filter(matches);
      show(list.indexOf(p));
      dialog.showModal();
    });
  });

  dialog.querySelector('.pd-close').addEventListener('click', function () { dialog.close(); });
  dialog.querySelector('.pd-prev').addEventListener('click', function () { show(current - 1); });
  dialog.querySelector('.pd-next').addEventListener('click', function () { show(current + 1); });
  dialog.addEventListener('click', function (e) { if (e.target === dialog) dialog.close(); });
  dialog.addEventListener('keydown', function (e) {
    if (e.key === 'ArrowRight') show(current + 1);
    if (e.key === 'ArrowLeft') show(current - 1);
  });

  render();
})();

// Download CV form
// Paste the address of your Google Apps Script web app here (see tools/cv-form/README.md)
var CV_ENDPOINT = 'https://script.google.com/macros/s/AKfycbwqupsygWu8cXDVOSMbmWdkUZq9LrjmgEPANU20XcIbu17to1yhzBrx8Pno3XXUjOCG/exec';
var CV_CONTACT_EMAIL = 'kingaxkornacka@gmail.com';

(function () {
  var dialog = document.querySelector('.cv-dialog');
  if (!dialog || typeof dialog.showModal !== 'function') return;

  var form = dialog.querySelector('.cv-form');
  var formStep = dialog.querySelector('.cv-form-step');
  var doneStep = dialog.querySelector('.cv-done');
  var submit = dialog.querySelector('.cv-submit');
  var formError = dialog.querySelector('.form-error');
  var email = form.elements.email;
  var source = form.elements.source;
  var details = form.elements.sourceDetails;
  var detailsField = document.getElementById('cv-source-details-field');
  var detailsLabel = document.getElementById('cv-source-details-label');
  var project = form.elements.project;
  var consent = form.elements.consent;
  var EMAIL_RE = /^[^\s@]+@[^\s@]+\.[a-z]{2,}$/i;

  document.querySelectorAll('[data-open-cv]').forEach(function (btn) {
    btn.addEventListener('click', function () {
      formStep.hidden = false;
      doneStep.hidden = true;
      dialog.showModal();
      email.focus();
    });
  });
  dialog.querySelectorAll('.cv-close, .cv-close-2').forEach(function (b) {
    b.addEventListener('click', function () { dialog.close(); });
  });
  dialog.addEventListener('click', function (e) { if (e.target === dialog) dialog.close(); });

  source.addEventListener('change', function () {
    var v = source.value;
    var show = v === 'Other' || v === 'Recommendation from a friend or colleague';
    detailsField.hidden = !show;
    detailsLabel.innerHTML = v === 'Other'
      ? 'Where did you find me? <span class="req">*</span>'
      : 'Who recommended me? <span class="opt">(optional)</span>';
    setError(source, '');
  });

  function setError(input, msg) {
    var el = document.getElementById(input.id + '-error');
    if (el) { el.textContent = msg; el.hidden = !msg; }
    input.setAttribute('aria-invalid', msg ? 'true' : 'false');
    if (msg) input.setAttribute('aria-describedby', input.id + '-error'); else input.removeAttribute('aria-describedby');
  }

  function validate() {
    var ok = true;
    var first = null;
    function fail(input, msg) { setError(input, msg); ok = false; if (!first) first = input; }

    var em = email.value.trim();
    if (!em) fail(email, 'Please enter your email.');
    else if (!EMAIL_RE.test(em)) fail(email, 'This doesn’t look like a valid email address.');
    else setError(email, '');

    if (!source.value) fail(source, 'Please choose an option.'); else setError(source, '');

    if (source.value === 'Other' && !details.value.trim()) fail(details, 'Please tell me where you found me.');
    else setError(details, '');

    if (project.value.trim().length < 10) fail(project, 'Please write at least a sentence about the project.');
    else setError(project, '');

    if (!consent.checked) fail(consent, 'Please agree so I can send you the CV.'); else setError(consent, '');

    if (first) first.focus();
    return ok;
  }

  var SERVER_ERRORS = {
    email: 'This doesn’t look like a valid email address.',
    disposable: 'Please use your regular email address, not a temporary one.',
    rate: 'You’ve just requested the CV – please wait a moment and try again.'
  };

  function showFormError(html) {
    formError.innerHTML = html;
    formError.hidden = !html;
  }

  function fallbackMessage() {
    return 'Sorry, something went wrong. Please <a href="mailto:' + CV_CONTACT_EMAIL +
      '?subject=CV%20request">email me</a> and I’ll send you my CV.';
  }

  form.addEventListener('submit', function (e) {
    e.preventDefault();
    showFormError('');
    if (!validate()) return;

    var payload = {
      email: email.value.trim(),
      name: form.elements.name.value.trim(),
      source: source.value,
      sourceDetails: detailsField.hidden ? '' : details.value.trim(),
      project: project.value.trim(),
      consent: consent.checked,
      website: form.elements.website.value
    };

    if (!CV_ENDPOINT) { showFormError(fallbackMessage()); return; }

    submit.disabled = true;
    submit.textContent = 'Sending…';

    fetch(CV_ENDPOINT, { method: 'POST', body: JSON.stringify(payload) })
      .then(function (r) { return r.json(); })
      .then(function (res) {
        if (!res || !res.ok) {
          if (res && res.error === 'email') { setError(email, SERVER_ERRORS.email); email.focus(); }
          else showFormError(SERVER_ERRORS[res && res.error] || fallbackMessage());
          return;
        }
        var title = doneStep.querySelector('.cv-done-title');
        var text = doneStep.querySelector('.cv-done-text');
        if (res.mode === 'email') {
          title.textContent = 'Check your inbox';
          text.textContent = 'I’ve sent my CV to ' + payload.email + '. If you can’t see it in a few minutes, check the spam folder.';
        } else {
          title.textContent = 'Your CV is downloading';
          text.innerHTML = 'If the download didn’t start, <a class="cv-link" target="_blank" rel="noopener">open the CV here</a>.';
          text.querySelector('a').href = res.url;
          window.location.href = res.url;
        }
        formStep.hidden = true;
        doneStep.hidden = false;
        form.reset();
        detailsField.hidden = true;
      })
      .catch(function () { showFormError(fallbackMessage()); })
      .then(function () {
        submit.disabled = false;
        submit.textContent = 'Get the CV';
      });
  });
})();
