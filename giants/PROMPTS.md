# Portraits for "We stand on the shoulders of giants"

Save each image here with the file name below (e.g. `giants/einstein.png` or `giants/einstein.jpg`; PNG, JPG and WEBP all work). The film picks them up
automatically. A missing image just shows the name card.

- **Transparent PNG:** its alpha channel is used as-is.
- **No transparency (any JPEG):** the portrait must be on a pure black background, and the film keys out the black.
- A gray-and-white checkerboard behind the person is fake transparency painted into the pixels. It will show up on screen, so regenerate that one on black.

Each portrait gets a soft cyan rim glow and a slow push-in, and flashes on the beat (two beats each).

## Prompt template (paste into Gemini, swapping in the line for each person)

> Stylized tribute portrait of {PERSON}, head and shoulders, three-quarter view, drawn as fine glowing
> cyan and white engraving lines with subtle magenta highlights, like a scientific wireframe illustration.
> Isolated on a solid pure black background (#000000), no text, no logo, no frame, centered, 2048×2048.

## The giants (file name: person to describe)

| file            | {PERSON}                                                                        |
|-----------------|----------------------------------------------------------------------------------|
| newton.png      | Isaac Newton, 17th-century English physicist, long curled wig                    |
| einstein.png    | Albert Einstein, physicist, wild white hair and moustache                        |
| schwarzschild.png | Karl Schwarzschild, early-1900s German astronomer, moustache, round glasses    |
| flamm.png       | Ludwig Flamm, early-1900s Austrian physicist, formal suit                        |
| rosen.png       | Nathan Rosen, 1930s physicist, dark hair, suit and tie                           |
| casimir.png     | Hendrik Casimir, Dutch physicist, glasses, 1950s suit                            |
| wheeler.png     | John Archibald Wheeler, American physicist, bow tie, warm smile                  |
| sagan.png       | Carl Sagan, astronomer and author, turtleneck and corduroy jacket                |
| thorne.png      | Kip Thorne, physicist, white beard                                               |
| hawking.png     | Stephen Hawking, physicist, glasses                                              |

To change who appears, or the order, edit the `GIANTS` list in `film.py`: each entry is the file key, the name and what they gave us.
