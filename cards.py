"""Explainer cards between the simulation segments (plain language, with references)."""
import textwrap
import numpy as np
from PIL import Image, ImageDraw
from raytrace import font
import physics as P

CARDS = {
"title": ("Wormhole time machines and the gold-ball test",
          ["A simulation of Nicolas's hypothesis about what stops a wormhole from becoming a time machine.",
           "Everything runs on real physics: special relativity for the motion and clocks, general relativity "
           "for the curved space and the light paths. One piece, the vacuum-energy pile-up, is a model, and it's labeled."],
          []),
"problem": ("The original problem",
            ["1988, Morris, Thorne and Yurtsever: take a traversable wormhole, fly one mouth away fast and bring it back. "
             "Time dilation leaves that mouth's clock behind, and the wormhole becomes a time machine.",
             "1990, Frolov and Novikov: you don't even need to move it. Put one mouth deeper in a gravity well and its "
             "clock falls behind just the same.",
             "1992, Hawking's chronology protection conjecture: right before a loop forms, light and vacuum "
             "fluctuations circulate through the wormhole, pile up, and destroy it.",
             "1991, Kim and Thorne: the pile-up may be weaker than Hawking feared. Whether it's strong enough is still open."],
            []),
"hypothesis": ("Nicolas's hypothesis",
               ["1. Nothing is too slow to count. Any relative motion or gravity difference desyncs the mouths' clocks, "
                "and unless the mouths keep flying apart, the drift eventually becomes a time machine.",
                "2. The wormhole's mass responds. Whatever passes through moves its mass from one mouth to the other, "
                "and mass changes how fast each mouth's clock runs.",
                "3. It dies before it breaks causality. At the extreme limit, the entrance mouth turns into a black hole "
                "that spaghettifies whatever is trying to time-travel.",
                "What the math says: (1) holds, and is what Frolov and Novikov found. (2) holds, and it's a runaway: "
                "sending mass back in time pushes the wormhole TOWARD the loop. (3) fits Hawking's conjecture; a mass-driven "
                "collapse like this wasn't in the papers we checked. It's an untested candidate mechanism."],
               []),
"read": ("How to read the diagram",
         ["Mouth A sits still. Mouth B rides a railgun to 0.6c, gets turned around by a far station, and comes home.",
          "The throat joins EQUAL clock readings: step into B when B's clock reads 114.7 s, and you step out of A when "
          "A's clock reads 114.7 s.",
          "B's clock runs slow, so going in at B drops you out of A earlier, by the clock offset.",
          "A time loop needs the jump back in time to beat the trip back through normal space.",
          "Top: real 3D space; the shells mark equal clock rates. Bottom: curved space drawn as a sheet, with the "
          "throat as a tube (drawn long; the real one is short). Time runs on a log scale."],
         []),
"see": ("What a person next to mouth B would see",
        ["Next: the view of someone floating 4 m from mouth B, moving with it. The glassy bubble IS the mouth.",
         "Inside it you see mouth A's neighborhood, 30 light-seconds away, including its railgun coils, bent into "
         "rings by the throat.",
         "Magenta lines are a grid painted on our sky. Cyan lines are a grid painted on A's sky, seen through the mouth. "
         "The way they bend is the warped space.",
         "Light is delayed, Doppler-shifted and lensed the way it really would be. The gold balls are real size (5 cm); "
         "circles mark every image of them.",
         "Time is in nanoseconds here: the ball moves at 0.974c relative to you."],
        []),
"copies": ("Why are there two copies of ball 1?",
           ["By its own clock, the ball goes in at B and comes out of A instantly.",
            f"But B's clock is {P.te1 - P.tx1:.1f} s behind A's. 'Out of A' happens at A-time {P.tx1:.1f} s, and "
            f"'in at B' at A-time {P.te1:.1f} s. So in A's frame, the ball comes out first.",
            f"No paradox yet: the copy can't get back to before it was launched ({P.t01:.1f} s), because the loop doesn't exist yet.",
            f"Exact bookkeeping: when the ball comes out, A loses {P.m_ball:.2f} kg. When it goes in, B gains {P.m_ball:.2f} kg. "
            "Total mass never changes.",
            "Heavier B means a slower B clock and a bigger offset: traffic going back in time pushes toward the loop. "
            "That's the runaway in the hypothesis."],
           []),
"last": ("The last instant",
         ["Ball 2 is timed to reach B exactly when the jump back equals the trip back: the moment a loop would form.",
          "Approaching that moment, vacuum energy circulates through the throat and piles up (Hawking's mechanism; "
          "the strength used here is a model).",
          f"Mouth B gains mass. Tides tear the gold apart {P.tau_shred:.1e} s before the loop, and B collapses into a "
          f"black hole {P.tau_hole:.1e} s before.",
          f"Both happen well before the Planck time ({P.t_planck:.1e} s), where known physics ends."],
         []),
"end": ("What this shows",
        ["Exact: the motion, the clocks, the loop condition, the mass bookkeeping, and the light paths (Ellis wormhole, "
         "Schwarzschild black hole).",
         "Model: how strong the vacuum pile-up is, and the tidal-stress estimate.",
         "The open question is still Hawking's: is the pile-up strong enough? Nicolas's mass-feedback runaway is one way "
         "it could be: every trip back in time makes the entrance mouth heavier, until it collapses."],
        ["Morris, Thorne & Yurtsever, Phys. Rev. Lett. 61, 1446 (1988)",
         "Frolov & Novikov, Phys. Rev. D 42, 1057 (1990)",
         "Kim & Thorne, Phys. Rev. D 43, 3929 (1991)",
         "Hawking, 'Chronology protection conjecture', Phys. Rev. D 46, 603 (1992)",
         "Visser, Lorentzian Wormholes (1995)",
         "Ellis, J. Math. Phys. 14, 104 (1973): the wormhole geometry used here",
         "James, von Tunzelmann, Franklin & Thorne, Am. J. Phys. 83, 486 (2015): wormhole ray tracing"]),
}

def card_image(key, size=(1280, 960)):
    title, paras, refs = CARDS[key]
    im = Image.new("RGB", size, (11, 12, 16)); dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, 10, size[1]], fill=(143, 135, 234))
    dr.text((60, 50), title, fill=(255, 255, 255), font=font(46))
    y = 140
    fb = font(29) if not refs else font(24)
    for p in paras:
        for ln in textwrap.wrap(p, 70 if not refs else 84):
            dr.text((60, y), ln, fill=(225, 225, 225), font=fb); y += 40 if not refs else 33
        y += 18
    if refs:
        y += 6; dr.text((60, y), "References", fill=(242, 194, 48), font=font(26)); y += 40
        for r in refs:
            dr.text((60, y), r, fill=(190, 190, 190), font=font(20)); y += 29
    return np.array(im)

def card_seconds(key):
    title, paras, refs = CARDS[key]
    words = sum(len(p.split()) for p in paras) + 3 * len(refs)
    return float(np.clip(words / 3.6 + 3.0, 6, 22))
