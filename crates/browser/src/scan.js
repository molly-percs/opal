(full => {
  const elements = [], text = [], fields = [], frames = [];
  let remaining = MAX_VISIBLE_CHARS;
  function collect(root, clip, x, y) {
    if (full) text.push((root.body || root.host)?.innerText || "");
    const walker = root.ownerDocument || root;
    const nodes = walker.createTreeWalker(root, full ? 1 : 5);
    for (let e; (e = nodes.nextNode());) {
      if (e.nodeType === 3) {
        if (!remaining || text.length >= MAX_VISIBLE_SNIPPETS || !e.data.trim() ||
            !e.parentElement || getComputedStyle(e.parentElement).visibility !== "visible") continue;
        const range = walker.createRange();
        range.selectNodeContents(e);
        const r = range.getBoundingClientRect();
        if (r.width && r.height && r.right+x > clip.left && r.left+x < clip.right &&
            r.bottom+y > clip.top && r.top+y < clip.bottom) {
          const line = Array.from(e.data.trim()).slice(0, Math.min(remaining, MAX_SNIPPET_CHARS)).join("");
          text.push(line);
          remaining -= Array.from(line).length;
        }
        continue;
      }
      const tag = e.localName, type = e.type;
      if (e.shadowRoot) collect(e.shadowRoot, clip, x, y);
      let role = e.getAttribute("role")?.split(" ")[0];
      if (tag === "iframe") role = "iframe";
      if (!role) {
        if (tag === "input") role = ["submit","reset","image","button","file"].includes(type) ? "button" :
          ["radio","checkbox","range","number"].includes(type) ? type : "textbox";
        else if (e.isContentEditable && !e.parentElement?.isContentEditable) role = "textbox";
        else if (tag === "a" && e.hasAttribute("href")) role = "link";
        else if (["button","textarea","select","summary","iframe","option","li"].includes(tag)) role = tag;
        else if (e.tabIndex >= 0 || e.hasAttribute("onclick")) role = "button";
        else continue;
      }
      const r = e.getBoundingClientRect();
      const rect = {left: Math.max(clip.left,Math.floor(x+r.left)), top: Math.max(clip.top,Math.floor(y+r.top)),
        right: Math.min(clip.right,Math.ceil(x+r.right)), bottom: Math.min(clip.bottom,Math.ceil(y+r.bottom))};
      if (tag === "iframe" && !e.contentDocument) frames.push(e.src);
      if (!r.width || !r.height || getComputedStyle(e).visibility !== "visible") continue;
      if (!full && (rect.left >= rect.right || rect.top >= rect.bottom)) continue;
      if (tag === "iframe" && e.contentDocument) {
        collect(e.contentDocument,rect,x+r.left+e.clientLeft,y+r.top+e.clientTop);
        continue;
      }
      const password = type === "password";
      const labelled = e.getAttribute("aria-labelledby")?.split(/\s+/).map(id => root.getElementById(id)?.textContent).join(" ");
      let name = (labelled || e.getAttribute("aria-label") || e.labels?.[0]?.innerText ||
        e.placeholder || e.alt || e.title || (tag === "input" ? (role === "button" && !password && e.value) : e.innerText) || e.name || "").trim();
      if (password) name = name.slice(0,490) + " [password]";
      if (tag === "iframe") name += " " + e.src;
      const value = !password && ["input","textarea","select"].includes(tag) ?
        (["radio","checkbox"].includes(type) ? String(e.checked) : e.value) : null;
      if (full) {
        if (value !== null || password || tag === "iframe") fields.push(name + (value === null ? "" : " " + value));
      } else if (elements.length < 1500) {
        elements.push({id:elements.length+1, name:name.slice(0,512), control_type:role, rect,
          value:value?.slice(0,2048) ?? null, enabled:!e.matches(":disabled") && !e.closest('[aria-disabled="true"],[inert]')});
      }
    }
  }
  collect(document,{left:0,top:0,right:innerWidth,bottom:innerHeight},0,0);
  return full ? [...text,...fields].join("\n").slice(0,12000) :
    {title:document.title,url:location.href,elements,text,frames};
})(FULL)