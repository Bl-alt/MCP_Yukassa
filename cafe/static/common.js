async function api(path, body) {
  const opts = body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  const r = await fetch(path, opts);
  let data = null;
  try { data = await r.json(); } catch (e) { data = {}; }
  if (!r.ok) {
    const err = new Error(data.error || data.detail || `Ошибка ${r.status}`);
    err.status = r.status;
    err.data = data;
    throw err;
  }
  return data;
}

const rub = (n) => `${Number(n).toLocaleString("ru-RU")} ₽`;

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (v === true) node.setAttribute(k, "");
    else if (v !== false && v != null) node.setAttribute(k, v);
  }
  for (const c of children.flat()) {
    if (c == null || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

const STATUS = {
  awaiting_payment: "Ждёт оплаты",
  paid: "Оплачен — готовим",
  ready: "Готов — можно забирать",
  cancelled: "Отменён",
  refund_needed: "Оплачен, но приготовить не можем — вернём деньги",
  refunded: "Отменён, деньги возвращены",
};
