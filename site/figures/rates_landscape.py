"""Print the energy landscape for a reversible jump."""

print("""<svg xmlns="http://www.w3.org/2000/svg" role="img" viewBox="0 0 640 300" width="100%">
<title>Energy barriers for a reversible jump</title>
<desc>State y lies below x, so ΔE is negative and the reverse barrier is higher.
The dashed raw saddle lies below x. The floor sets its minimum allowed energy to that of x.</desc>
<defs>
<marker id="rates-arrow" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto-start-reverse">
<path class="ok-muted" fill="none" d="M1 1L6 3.5L1 6"/>
</marker>
</defs>
<path class="ok-muted" d="M40 255V30" marker-end="url(#rates-arrow)"/>
<text class="ok-muted" transform="translate(25 142) rotate(-90)" text-anchor="middle">energy</text>
<text class="ok-muted" x="330" y="283" text-anchor="middle">reaction coordinate</text>
<path class="ok-rule" fill="none" stroke-dasharray="4 3" d="M230 70H420 M180 200H600 M480 230H600"/>
<path class="ok-ink" stroke-width="2" fill="none"
      d="M60 65 C90 155 120 200 180 200 C240 200 270 70 330 70
         C390 70 420 230 480 230 C540 230 570 145 600 65"/>
<path class="ok-d2" stroke-dasharray="5 4" fill="none"
      d="M180 200 C210 200 230 230 260 230 C290 230 300 215 330 215 C360 215 420 230 480 230"/>
<text class="ok-label" x="180" y="220" text-anchor="middle">x</text>
<text class="ok-label" x="480" y="250" text-anchor="middle">y</text>
<text class="ok-label" x="330" y="57" text-anchor="middle">E<tspan baseline-shift="sub" font-size="10">s</tspan></text>
<text class="ok-muted" x="330" y="27" text-anchor="middle"><tspan font-size="11">floor: saddle raised to max(E<tspan baseline-shift="sub" font-size="8">x</tspan>, E<tspan baseline-shift="sub" font-size="8">y</tspan>)</tspan></text>
<text class="ok-muted" x="330" y="248" text-anchor="middle"><tspan font-size="11">raw saddle below E<tspan baseline-shift="sub" font-size="8">x</tspan></tspan></text>
<g marker-start="url(#rates-arrow)" marker-end="url(#rates-arrow)">
<line class="ok-muted" x1="230" y1="200" x2="230" y2="70"/>
<line class="ok-muted" x1="420" y1="230" x2="420" y2="70"/>
<line class="ok-muted" x1="560" y1="200" x2="560" y2="230"/>
</g>
<text class="ok-label" x="188" y="125" text-anchor="middle">E<tspan baseline-shift="sub" font-size="10">m</tspan>(x→y)</text>
<text class="ok-label" x="462" y="125" text-anchor="middle">E<tspan baseline-shift="sub" font-size="10">m</tspan>(y→x)</text>
<text class="ok-label" x="582" y="220" text-anchor="middle">ΔE</text>
</svg>""")
