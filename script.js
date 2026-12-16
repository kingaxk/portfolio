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
