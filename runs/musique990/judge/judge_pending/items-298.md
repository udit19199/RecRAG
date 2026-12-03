Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 1 items.

=== ITEM id=a4d5484c88c7d118 ===
Gold sentences and facts:
Sentence 0: Morris Mike Medavoy (born January 21, 1941) is an American film producer and executive, co-founder of Orion Pictures (1978), former chairman of TriStar Pictures, former head of production for United Artists (1974–1978) and current chairman and CEO of Phoenix Pictures.
  Fact 0.0: Morris Mike Medavoy was born January 21, 1941.
  Fact 0.1: Morris Mike Medavoy is an American film producer and executive.
  Fact 0.2: Morris Mike Medavoy is a co-founder of Orion Pictures (1978).
  Fact 0.3: Morris Mike Medavoy is a former chairman of TriStar Pictures.
  Fact 0.4: Morris Mike Medavoy is a former head of production for United Artists (1974–1978).
  Fact 0.5: Morris Mike Medavoy is the current chairman and CEO of Phoenix Pictures.
Sentence 1: Yankovic and Levey wrote the film after Yankovic's second studio album, looking to apply the musician's parody and comedy to film, and chose the approach of George being a straight man with a vivid imagination to support the inclusion of parodies within the film. They struggled with finding a film production company for financing the film, but were eventually able to get Orion Pictures' support after stating they could keep the film costs under $5 million. Principal filming took place around Tulsa, Oklahoma, with many of the extras for the film from the Tulsa and Dallas, Texas areas.
  Fact 1.0: Yankovic and Levey wrote the film after Yankovic's second studio album.
  Fact 1.1: Yankovic and Levey wanted to apply the musician's parody and comedy to film.
  Fact 1.2: Yankovic and Levey chose the approach of George being a straight man with a vivid imagination.
  Fact 1.3: This approach supported the inclusion of parodies within the film.
  Fact 1.4: Yankovic and Levey struggled with finding a film production company for financing the film.
  Fact 1.5: Yankovic and Levey were eventually able to get Orion Pictures' support after stating they could keep the film costs under $5 million.
  Fact 1.6: Principal filming took place around Tulsa, Oklahoma.
  Fact 1.7: Many of the extras for the film came from the Tulsa and Dallas, Texas areas.

Retrieved items:
<item 1>
Universal Pictures
Universal owned the rights to the "Oswald the Lucky Rabbit" character, although Walt Disney and Ub Iwerks had created Oswald, and their films had enjoyed a
successful theatrical run. After Charles Mintz had unsuccessfully demanded that Disney accept a lower fee for producing the property, Mintz produced the films
with his own group of animators. Instead, Disney and Iwerks created Mickey Mouse who in 1928 stared in the first "sync" sound animated short, Steamboat Willie.
This moment effectively launched Walt Disney Studios' foothold, while Universal became a minor player in film animation. Universal subsequently severed its link
to Mintz and formed its own in-house animation studio to produce Oswald cartoons headed by Walter Lantz.
</item 1>

<item 2>
UHF (film)
Yankovic and Levey wrote the film after Yankovic's second studio album, looking to apply the musician's parody and comedy to film, and chose the approach of
George being a straight man with a vivid imagination to support the inclusion of parodies within the film. They struggled with finding a film production company
for financing the film, but were eventually able to get Orion Pictures' support after stating they could keep the film costs under $5 million. Principal filming
took place around Tulsa, Oklahoma, with many of the extras for the film from the Tulsa and Dallas, Texas areas.
</item 2>

<item 3>
Amblimation
Amblimation was the animation production arm of Steven Spielberg's Amblin Entertainment. It only made three films: "" (1991), "We're Back! A Dinosaur's Story"
(1993) and "Balto" (1995), which were all distributed by Universal Pictures. The studio was shut down in 1997 and some of the Amblimation staff went on to join
DreamWorks Animation, which was later acquired in 2016, by Universal's parent company NBCUniversal for $3.8 billion, making it Universal's third animation unit
following Universal Animation Studios and Illumination. The company's mascot, Fievel Mousekewitz ("An American Tail"), appears in its production logo. A project
to adapt the 1981 Andrew Lloyd Webber musical "Cats" was in the making, but was abandoned with the studio's closure.
</item 3>

<item 4>
The Man from U.N.C.L.E.
Originally, co-creator Sam Rolfe wanted to leave the meaning of U.N.C.L.E. ambiguous so it could refer to either ``Uncle Sam ''or the United Nations. Concerns
by Metro - Goldwyn - Mayer's (MGM) legal department about using`` U.N.'' for commercial purposes resulted in the producers' clarification that U.N.C.L.E. was an
acronym for the United Network Command for Law and Enforcement. Each episode had an ``acknowledgement ''to the U.N.C.L.E. in the end titles.
</item 4>

<item 5>
Warner Records
Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self -
distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location
Burbank, California, U.S. Official website warnerbrosrecords.com
</item 5>

<item 6>
Paul Allen
Allen and his sister Jody Allen together were the owners and executive producers of Vulcan Productions, a television and film production company headquartered
in Seattle within the entertainment division of Vulcan Inc. Their films have received various recognition, ranging from a Peabody to Independent Spirit Awards,
Grammys and Emmys. In 2014 alone, Allen's film, "We The Economy," won 12 awards including a Webby award for best Online News & Politics Series. The films have
also been nominated for Golden Globes and Academy Awards among many others. Vulcan Productions' films and documentary projects include "Far from Heaven" (2002),
"Hard Candy" (2005), "Rx for Survival: A Global Health Challenge" (2005), "Where God Left His Shoes" (2006), "" (2007), "This Emotional Life" (2010), "We The
Economy" (2014) "Racing Extinction" (2015) and Oscar-nominated "Body Team 12" (2015).
</item 6>

<item 7>
Amblin Entertainment
Amblin Entertainment is an American film production company founded by director and producer Steven Spielberg, and film producers Kathleen Kennedy and Frank
Marshall in 1981. The company's headquarters are located on the backlot of Universal Studios in Universal City, California. The company distributes all of the
films from Amblin Partners under the Amblin Entertainment name.
</item 7>

<item 8>
Mike Medavoy
Morris Mike Medavoy (born January 21, 1941) is an American film producer and executive, co-founder of Orion Pictures (1978), former chairman of TriStar
Pictures, former head of production for United Artists (1974–1978) and current chairman and CEO of Phoenix Pictures.
</item 8>

<item 9>
Tundra Publishing
Tundra Publishing was a Northampton, Massachusetts-based comic book publisher founded by Kevin Eastman in 1990. The company was founded to provide a venue for
adventurous, creator-owned work by talented cartoonists and illustrators. Its publications were noted in the trade for their high production values, including
glossy paper stock, full-color printing, and square binding. Tundra was one of the earlier creator-owned companies, before the formation of Image Comics and
Dark Horse Comics' Legends imprint.
</item 9>

<item 10>
Unisys
Unisys was formed in 1986 through the merger of mainframe corporations Sperry and Burroughs, with Burroughs buying Sperry for $4.8 billion. The name was chosen
from over 31,000 submissions in an internal competition when Christian L Machen submitted the word "Unisys" which was composed of parts of the words "united",
"information" and "systems".
</item 10>
=== END ITEM id=a4d5484c88c7d118 ===
