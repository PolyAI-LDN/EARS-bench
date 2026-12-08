// EARS-bench landing page: table of contents, sortable tables and example cards. The page works without this script.
(() => {
  const $ = (sel, root = document) => root.querySelector(sel);

  // Table of contents, built from the numbered sections so it always matches the page.
  function initToc() {
    const nav = $('#toc');
    const sections = [...document.querySelectorAll('main > section.section[id]')].filter((sec) => $('.kicker', sec));
    if (!nav || !sections.length) return;
    const list = $('ol', nav);
    const links = sections.map((sec) => {
      const kicker = $('.kicker', sec);
      const num = $('.num', kicker) ? $('.num', kicker).textContent.trim() : '';
      const link = document.createElement('a');
      link.href = `#${sec.id}`;
      const n = document.createElement('span');
      n.className = 'n';
      n.textContent = num;
      const t = document.createElement('span');
      t.className = 't';
      t.textContent = kicker.textContent.replace(num, '').trim();
      link.append(n, t);
      const li = document.createElement('li');
      li.append(link);
      list.append(li);
      return link;
    });
    const setCurrent = (i) => links.forEach((link, k) => {
      if (k === i) link.setAttribute('aria-current', 'location'); else link.removeAttribute('aria-current');
    });
    const atEnd = () => window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4;
    const spy = new IntersectionObserver((entries) => {
      if (atEnd()) { setCurrent(sections.length - 1); return; }
      for (const entry of entries) if (entry.isIntersecting) setCurrent(sections.indexOf(entry.target));
    }, { rootMargin: '-25% 0px -70% 0px' });
    sections.forEach((sec) => spy.observe(sec));
    window.addEventListener('scroll', () => { if (atEnd()) setCurrent(sections.length - 1); }, { passive: true });
    const hero = $('.hero');
    if (hero) {
      new IntersectionObserver(([entry]) => {
        nav.classList.toggle('show', !entry.isIntersecting);
        if (entry.isIntersecting) setCurrent(-1);
      }).observe(hero);
    } else nav.classList.add('show');
  }

  // Sortable tables. Each sortable <th> has data-sort="num" or "text". Each cell to sort on has data-v,
  // else its text is used. Rows inside a table with group rows are not sortable.
  function initSort() {
    document.querySelectorAll('table[data-sortable]').forEach((table) => {
      const heads = [...table.querySelectorAll('thead th')];
      const body = table.tBodies[0];
      heads.forEach((th, col) => {
        if (!th.dataset.sort) return;
        const label = th.innerHTML;
        th.textContent = '';
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.innerHTML = label;
        th.append(btn);
        btn.addEventListener('click', () => {
          const desc = th.getAttribute('aria-sort') !== 'descending';
          heads.forEach((h) => h.removeAttribute('aria-sort'));
          th.setAttribute('aria-sort', desc ? 'descending' : 'ascending');
          const key = (row) => {
            const cell = row.children[col];
            const v = cell.dataset.v !== undefined ? cell.dataset.v : cell.textContent.trim();
            return th.dataset.sort === 'num' ? parseFloat(v) : v.toLowerCase();
          };
          const rows = [...body.rows];
          rows.sort((a, b) => {
            const ka = key(a);
            const kb = key(b);
            if (ka === kb) return 0;
            return (ka < kb ? -1 : 1) * (desc ? -1 : 1);
          });
          rows.forEach((row) => body.append(row));
        });
      });
    });
  }

  // A link to something inside a folded box, such as a footnote mark or a track name, opens the box first.
  function initFolds() {
    const open = (hash) => {
      const target = hash && hash.length > 1 && document.getElementById(hash.slice(1));
      const box = target && target.closest('details');
      if (box) box.open = true;
    };
    document.querySelectorAll('a[href^="#"]').forEach((a) => {
      a.addEventListener('click', () => open(a.getAttribute('href')));
    });
    open(window.location.hash);
  }

  // Example cards. Picking an option marks it right or wrong, shows the correct one and opens the answer.
  function initExamples() {
    document.querySelectorAll('.example').forEach((card) => {
      const options = [...card.querySelectorAll('.opt')];
      options.forEach((opt) => {
        opt.addEventListener('click', () => {
          options.forEach((o) => o.classList.remove('is-correct', 'is-wrong'));
          const right = options.find((o) => o.hasAttribute('data-correct'));
          if (right) right.classList.add('is-correct');
          if (opt !== right) opt.classList.add('is-wrong');
          const answer = card.querySelector('.ex-answer');
          if (answer) answer.open = true;
        });
      });
    });
    // Playing one clip pauses the others.
    const players = [...document.querySelectorAll('.example audio')];
    players.forEach((player) => {
      player.addEventListener('play', () => players.forEach((other) => { if (other !== player) other.pause(); }));
    });
  }

  const safe = (fn) => Promise.resolve().then(fn).catch((err) => console.error(err));
  safe(initToc);
  safe(initSort);
  safe(initFolds);
  safe(initExamples);
})();
