for (const panel of document.querySelectorAll(".selection")) {
  const inputs = [...panel.querySelectorAll("input")];
  const outputs = panel.querySelectorAll("output");
  const bars = panel.querySelectorAll(".intervals span");
  const marker = panel.querySelector(".intervals i");

  function update() {
    const [a, b, c, draw] = inputs.map(input => input.valueAsNumber);
    const total = a + b + c;
    let cumulative = 0;
    let selected;
    [a, b, c].forEach((rate, i) => {
      cumulative += rate;
      // Compare integers to keep exact interval boundaries right-open.
      if (!selected && draw * total < 100 * cumulative) selected = "ABC"[i];
      const pct = total ? 100 * rate / total : 0;
      outputs[i].textContent = total ? `${rate} · ${pct.toFixed(1)}%` : rate;
      bars[i].style.width = pct + "%";
      bars[i].textContent = rate ? "ABC"[i] : "";
    });
    marker.hidden = !total;
    marker.style.left = draw + "%";
    outputs[3].textContent = (draw / 100).toFixed(2);
    const points = Array.from({length: 129}, (_, i) =>
      `${32 + 2 * i},${118 - 106 * Math.exp(-total * i / 128)}`);
    panel.querySelector("polyline").setAttribute("points", points.join(" "));
    panel.querySelector(".summary").textContent = total
      ? `Event ${selected} · Total ${total} s⁻¹ · Mean wait ${(1 / total).toFixed(3)} s`
      : "Absorbed · No event can fire. The wait is infinite.";
  }

  panel.addEventListener("input", update);
  panel.querySelector("button").addEventListener("click", () => {
    for (const input of inputs) input.value = input.defaultValue;
    update();
  });
  update();
  panel.hidden = false;
}
