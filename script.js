// Project filters in the "Selected work" section
(function () {
  var chips = document.querySelectorAll('.chip[data-filter]');
  var projects = document.querySelectorAll('.project');

  chips.forEach(function (chip) {
    chip.addEventListener('click', function () {
      var filter = chip.getAttribute('data-filter');

      chips.forEach(function (c) {
        var active = c === chip;
        c.classList.toggle('is-active', active);
        c.setAttribute('aria-pressed', active ? 'true' : 'false');
      });

      projects.forEach(function (p) {
        var tags = p.getAttribute('data-tags').split('|');
        p.hidden = filter !== 'All' && tags.indexOf(filter) === -1;
      });
    });
  });
})();
