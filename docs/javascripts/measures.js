// Derive the controls from the rendered table. The full guide works without JS.
(() => {
  const panel = document.getElementById("measure-filter");
  if (!panel) return;
  const table = panel.nextElementSibling?.closest("table")
    || panel.nextElementSibling?.querySelector("table");
  if (!table) return;

  table.dataset.measureList = "";
  const rows = [...table.tBodies[0].rows];
  const options = [...new Set(rows.map(row => row.cells[1].textContent))];
  panel.innerHTML = `
    <label>Focus<select><option value="">All topics</option></select></label>
    <label><input type="checkbox">No labels required</label>
    <label><input type="checkbox">Pointwise scores</label>
    <button type="button">Reset</button>
    <output aria-live="polite"></output>`;
  const focus = panel.querySelector("select");
  const [unlabeled, pointwise] = panel.querySelectorAll("input");
  for (const name of options) focus.add(new Option(name, name));
  function update() {
    let count = 0;
    for (const row of rows) {
      const [, topic, , labels, local] = row.cells;
      row.hidden = (focus.value && topic.textContent !== focus.value)
        || (unlabeled.checked && labels.textContent === "Yes")
        || (pointwise.checked && local.textContent !== "Yes");
      if (!row.hidden) count++;
    }
    panel.querySelector("output").value = count
      ? `${count} of ${rows.length} measures`
      : "No matches. Reset or change a filter.";
  }
  panel.addEventListener("change", update);
  panel.querySelector("button").addEventListener("click", () => {
    focus.value = "";
    unlabeled.checked = pointwise.checked = false;
    update();
  });
  update();
})();
