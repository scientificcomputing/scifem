// Copyright (C) 2026 Jørgen S. Dokken
//
// This file is part of scifem
//
// SPDX-License-Identifier:    MIT
//
// Read the Docs-style version switcher (bottom right).
// .github/scripts/docs_site.py adds it to every page of every version when the
// web page is put together, so old builds get it without being rebuilt. It
// reads the versions from versions.json at the root of the web page, which is
// one folder up from here.
(() => {
  // Not inside frames, such as the 3D viewer of a pyvista plot
  if (window.self !== window.top)
    return;
  const root = new URL("..", document.currentScript.src);
  if (!location.pathname.startsWith(root.pathname))
    return;
  const [current, ...rest]
      = location.pathname.slice(root.pathname.length).split("/");
  // The page within its version, "" for the front page
  const page = rest.join("/");

  const home = (version) => new URL(version + "/", root).href;
  const samePage = (version) => new URL(version + "/" + page, root).href;
  // The newest release is published as stable: its own folder only has
  // redirects
  const folder = (v) => v.folder ?? v.version;
  // stable and the release it is a copy of are the same version
  const release = (v) => v.release ?? v.version;

  // The same page may not exist in the other version: then go to its front page
  async function go(version)
  {
    let exists = page === "";
    if (!exists)
    {
      exists = await fetch(samePage(version), {
                 method : "HEAD"
               }).then((r) => r.ok, () => false);
    }
    location.href = exists ? samePage(version) + location.search + location.hash
                           : home(version);
  }

  const STYLE = `
    #scifem-versions { position: fixed; right: 1rem; bottom: 1rem; z-index: 1000;
      font-size: 0.85rem; font-family: var(--pst-font-family-base, sans-serif); }
    #scifem-versions > button { cursor: pointer; border-radius: 0.35rem; padding: 0.35rem 0.75rem;
      border: 1px solid var(--pst-color-border, #ccc);
      background: var(--pst-color-surface, #f5f5f5); color: var(--pst-color-text-base, #222);
      box-shadow: 0 2px 6px rgba(0, 0, 0, 0.2); }
    #scifem-versions > button::before { content: "v: "; color: var(--pst-color-primary, #0a7d91); }
    #scifem-versions ul { display: none; position: absolute; right: 0; bottom: calc(100% + 0.4rem);
      margin: 0; padding: 0.3rem 0; list-style: none; min-width: 10rem; border-radius: 0.35rem;
      border: 1px solid var(--pst-color-border, #ccc);
      background: var(--pst-color-surface, #f5f5f5); box-shadow: 0 2px 6px rgba(0, 0, 0, 0.2); }
    #scifem-versions.open ul { display: block; }
    #scifem-versions li a { display: block; padding: 0.25rem 0.9rem; text-decoration: none;
      color: var(--pst-color-text-base, #222); }
    #scifem-versions li a:hover, #scifem-versions li a:focus-visible {
      background: var(--pst-color-background, #fff); }
    #scifem-versions li a[aria-current] { font-weight: bold; color: var(--pst-color-primary, #0a7d91); }
  `;

  fetch(new URL("versions.json", root))
      .then((r) => (r.ok ? r.json() : Promise.reject(r.status)))
      .then((versions) => {
        const entry = versions.find((v) => folder(v) === current);
        if (!entry)
          return;
        const same = (v) => release(v) === release(entry);
        const style = document.createElement("style");
        style.textContent = STYLE;
        document.head.append(style);

        const container = document.createElement("div");
        container.id = "scifem-versions";
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = entry.name;
        button.setAttribute("aria-label",
                            "Choose a version of the documentation");
        button.setAttribute("aria-expanded", "false");
        const list = document.createElement("ul");
        for (const v of versions)
        {
          const a = document.createElement("a");
          a.textContent = v.name;
          // Points at the same page, so middle-click and copying the link work
          a.href = samePage(folder(v));
          if (same(v))
            a.setAttribute("aria-current", "page");
          a.addEventListener("click", (e) => {
            if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey
                || e.altKey)
              return;
            e.preventDefault();
            if (same(v))
              setOpen(false);
            else
              go(folder(v));
          });
          const li = document.createElement("li");
          li.append(a);
          list.append(li);
        }
        const setOpen = (open) => {
          container.classList.toggle("open", open);
          button.setAttribute("aria-expanded", String(open));
        };
        button.addEventListener(
            "click", () => setOpen(!container.classList.contains("open")));
        document.addEventListener("click", (e) => {
          if (!container.contains(e.target))
            setOpen(false);
        });
        document.addEventListener("keydown", (e) => {
          if (e.key === "Escape")
            setOpen(false);
        });
        container.append(list, button);
        document.body.append(container);
      })
      .catch(() => {});
})();
