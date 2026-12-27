// Enough of a DOM for the answer, its citations and the papers (test_page.py).
const scrolled = [];
class Node {
  constructor(tag, data) { Object.assign(this, { tag, data, kids: [], on: {}, attrs: {}, value: "", options: [], hidden: true }); }
  get nodeType() { return this.tag === "#text" ? 3 : 1; }
  get textContent() { return this.tag === "#text" ? this.data : this.kids.map(k => k.textContent).join(""); }
  set textContent(t) { this.kids = []; if (t !== "") this.append(String(t)); }
  get nextSibling() { return this.parent.kids[this.parent.kids.indexOf(this) + 1] ?? null; }
  insertBefore(k, next) { k.parent = this; this.kids.splice(next ? this.kids.indexOf(next) : this.kids.length, 0, k); }
  append(...ks) { for (const k of ks) this.insertBefore(k instanceof Node ? k : new Node("#text", k), null); }
  replaceChildren(...ks) { this.kids = []; this.append(...ks); }
  remove() { this.parent.kids.splice(this.parent.kids.indexOf(this), 1); }
  splitText(n) { const rest = new Node("#text", this.data.slice(n)); this.data = this.data.slice(0, n); this.parent.insertBefore(rest, this.nextSibling); return rest; }
  setAttribute(k, v) { this.attrs[k] = v; }
  getAttribute(k) { return this.attrs[k]; }
  addEventListener(what, f) { this.on[what] = f; }
  scrollIntoView() { scrolled.push(this.id); }
  all(cls) { return this.kids.flatMap(k => [...(k.className === cls ? [k] : []), ...k.all(cls)]); }
}
const elements = {};
const document = {
  getElementById: id => elements[id] ??= Object.assign(new Node("div"), { id }),
  createElement: tag => new Node(tag), createTextNode: t => new Node("#text", t),
  querySelectorAll: q => q === "#answer .cite" ? elements.answer.all("cite") : [],
  querySelector: q => q === "#answer .evidence" ? elements.answer.all("evidence")[0] : document.getElementById(q),
};
const fetch = () => new Promise(() => {});
