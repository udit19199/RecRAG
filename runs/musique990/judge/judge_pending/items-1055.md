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

This file has 2 items.

=== ITEM id=547f9d1d276ad7a9 ===
Gold sentences and facts:
Sentence 0: Chivalry and the ethos of courtly love developed in royal and noble courts. This culture was expressed in the vernacular languages rather than Latin, and comprised poems, stories, legends, and popular songs spread by troubadours, or wandering minstrels. Often the stories were written down in the chansons de geste, or "songs of great deeds", such as The Song of Roland or The Song of Hildebrand. Secular and religious histories were also produced. Geoffrey of Monmouth (d. c. 1155) composed his Historia Regum Britanniae, a collection of stories and legends about Arthur. Other works were more clearly history, such as Otto von Freising's (d. 1158) Gesta Friderici Imperatoris detailing the deeds of Emperor Frederick Barbarossa, or William of Malmesbury's (d. c. 1143) Gesta Regum on the kings of England.
  Fact 0.0: Chivalry and the ethos of courtly love developed in royal and noble courts.
  Fact 0.1: This culture was expressed in the vernacular languages rather than Latin.
  Fact 0.2: This culture comprised poems, stories, legends, and popular songs spread by troubadours, or wandering minstrels.
  Fact 0.3: Often the stories were written down in the chansons de geste, or "songs of great deeds", such as The Song of Roland or The Song of Hildebrand.
  Fact 0.4: Secular and religious histories were also produced.
  Fact 0.5: Geoffrey of Monmouth (d. c. 1155) composed his Historia Regum Britanniae, a collection of stories and legends about Arthur.
  Fact 0.6: Otto von Freising (d. 1158) wrote Gesta Friderici Imperatoris, detailing the deeds of Emperor Frederick Barbarossa.
  Fact 0.7: William of Malmesbury (d. c. 1143) wrote Gesta Regum on the kings of England.
  Fact 0.8: Gesta Friderici Imperatoris and Gesta Regum were more clearly history than the other works.
Sentence 1: Like the rock on which Edinburgh Castle is built, it was formed by an extinct volcano system of Carboniferous age (lava samples have been dated at 341 to 335 million years old), which was eroded by a glacier moving from west to east during the Quaternary (approximately the last two million years), exposing rocky crags to the west and leaving a tail of material swept to the east. This is how the Salisbury Crags formed and became basalt cliffs between Arthur's Seat and the city centre. From some angles, Arthur's Seat resembles a lion couchant. Two of the several extinct vents make up the 'Lion's Head' and the 'Lion's Haunch'.
  Fact 1.0: Arthur's Seat was formed by an extinct volcano system of Carboniferous age, like the rock on which Edinburgh Castle is built.
  Fact 1.1: Lava samples from the volcano system have been dated at 341 to 335 million years old.
  Fact 1.2: The volcano system was eroded by a glacier moving from west to east during the Quaternary (approximately the last two million years).
  Fact 1.3: The glacier exposed rocky crags to the west and left a tail of material swept to the east.
  Fact 1.4: The Salisbury Crags formed this way and became basalt cliffs between Arthur's Seat and the city centre.
  Fact 1.5: From some angles, Arthur's Seat resembles a lion couchant.
  Fact 1.6: Two of the several extinct vents make up the 'Lion's Head' and the 'Lion's Haunch'.

Retrieved items:
<item 1>
King Arthur
The historical basis for the King Arthur legend has long been debated by scholars. One school of thought, citing entries in the Historia Brittonum (History of
the Britons) and Annales Cambriae (Welsh Annals), sees Arthur as a genuine historical figure, a Romano - British leader who fought against the invading Anglo -
Saxons some time in the late 5th to early 6th century. The Historia Brittonum, a 9th - century Latin historical compilation attributed in some late manuscripts
to a Welsh cleric called Nennius, contains the first datable mention of King Arthur, listing twelve battles that Arthur fought. These culminate in the Battle of
Badon, where he is said to have single - handedly killed 960 men. Recent studies, however, question the reliability of the Historia Brittonum.
</item 1>

<item 2>
The Last Sleep of Arthur in Avalon
The Last Sleep of Arthur in Avalon is a painting by Edward Burne-Jones, started in 1881. The massive painting measures 279 cm × 650 cm, and is widely considered
to be Burne-Jones's "magnum opus".
</item 2>

<item 3>
Great Britain
After the Anglo - Saxon period, Britain was used as a historical term only. Geoffrey of Monmouth in his pseudohistorical Historia Regum Britanniae (c. 1136)
refers to the island as Britannia major (``Greater Britain ''), to distinguish it from Britannia minor (`` Lesser Britain''), the continental region which
approximates to modern Brittany, which had been settled in the fifth and sixth centuries by migrants from Britain. The term Great Britain was first used
officially in 1474, in the instrument drawing up the proposal for a marriage between Cecily the daughter of Edward IV of England, and James the son of James III
of Scotland, which described it as ``this Nobill Isle, callit Gret Britanee ''. It was used again in 1604, when King James VI and I styled himself`` King of
Great Brittaine, France and Ireland''.
</item 3>

<item 4>
Volcano
Scientists usually consider a volcano to be erupting or likely to erupt if it is currently erupting, or showing signs of unrest such as unusual earthquake
activity or significant new gas emissions. Most scientists consider a volcano active if it has erupted in the last 10,000 years (Holocene times) -- the
Smithsonian Global Volcanism Program uses this definition of active. Most volcanoes are situated on the Pacific Ring of Fire. An estimated 500 million people
live near active volcanoes.
</item 4>

<item 5>
Porrex II
Porrex II was a legendary king of the Britons as recounted in Geoffrey of Monmouth's "Historia Regum Britanniae". His father was King Millus and he was
succeeded by his son, Cherin.
</item 5>

<item 6>
Arthur's Seat
Like the rock on which Edinburgh Castle is built, it was formed by an extinct volcano system of Carboniferous age (lava samples have been dated at 341 to 335
million years old), which was eroded by a glacier moving from west to east during the Quaternary (approximately the last two million years), exposing rocky
crags to the west and leaving a tail of material swept to the east. This is how the Salisbury Crags formed and became basalt cliffs between Arthur's Seat and
the city centre. From some angles, Arthur's Seat resembles a lion couchant. Two of the several extinct vents make up the 'Lion's Head' and the 'Lion's Haunch'.
</item 6>

<item 7>
Cherin
Cherin was a legendary king of the Britons as recounted in Geoffrey of Monmouth's "Historia Regum Britanniae". His father was King Porrex II and he was
succeeded by his three sons in turn, Fulgenius, Edadus, and Andragius.
</item 7>

<item 8>
Mount Hood
The last three eruptions at Mount Hood occurred within the past 1,800 years from vents high on the southwest flank and produced deposits that were distributed
primarily to the south and west along the Sandy and Zigzag rivers. The last eruptive period took place around 220 to 170 years ago, when dacitic lava domes,
pyroclastic flows and mudflows were produced without major explosive eruptions. The prominent Crater Rock just below the summit is hypothesized to be the
remains of one of these now - eroded domes. This period includes the last major eruption of 1781 to 1782 with a slightly more recent episode ending shortly
before the arrival of the explorers Lewis and Clark in 1805. The latest minor eruptive event occurred in August 1907.
</item 8>

<item 9>
Eldol
Eldol () is a legendary king of Britain in Geoffrey of Monmouth's c. 1136 work "Historia Regum Britanniae" ("The History of the Kings of Britain").
</item 9>

<item 10>
Peredurus
Peredurus () is a legendary king of the Britons in Geoffrey of Monmouth's pseudohistorical chronicle "Historia Regum Britanniae". According to Geoffrey, he was
the youngest son of King Morvidus and brother of Gorbonianus, Archgallo, Elidurus, and Ingenius.
</item 10>
=== END ITEM id=547f9d1d276ad7a9 ===

=== ITEM id=c180866418651103 ===
Gold sentences and facts:
Sentence 0: The character was played by Claudia Wells in Back to the Future. However, Wells was not available to film the sequels for personal reasons, and the role was recast to Elisabeth Shue although Wells reprised her role as Jennifer in Back to the Future: The Game as a punk rock version of her character. Consequently, the opening scene of Back to the Future Part II was re-shot with Shue taking Wells' place, rather than using the ending of Back to the Future. In the spin - off Back to the Future: the Animated Series, Jennifer was voiced by Cathy Cavadini.
  Fact 0.0: The character was played by Claudia Wells in Back to the Future.
  Fact 0.1: Claudia Wells was not available to film the sequels of Back to the Future for personal reasons.
  Fact 0.2: The role of the character was recast to Elisabeth Shue.
  Fact 0.3: Claudia Wells reprised her role as Jennifer in Back to the Future: The Game.
  Fact 0.4: In Back to the Future: The Game, Claudia Wells played Jennifer as a punk rock version of her character.
  Fact 0.5: The opening scene of Back to the Future Part II was re-shot with Elisabeth Shue taking the place of Claudia Wells.
  Fact 0.6: The opening scene of Back to the Future Part II was re-shot rather than using the ending of Back to the Future.
  Fact 0.7: The re-shoot of the opening scene was a consequence of the recasting.
  Fact 0.8: In the spin-off Back to the Future: The Animated Series, Jennifer was voiced by Cathy Cavadini.
Sentence 1: Marty Jr. and Marlene McFly (both portrayed by Michael J. Fox) are Marty McFly and Jennifer Parker's future fraternal twin son and daughter in Part II.
  Fact 1.0: Marty Jr. is portrayed by Michael J. Fox.
  Fact 1.1: Marlene McFly is portrayed by Michael J. Fox.
  Fact 1.2: Marty Jr. and Marlene McFly are the future fraternal twin son and daughter of Marty McFly and Jennifer Parker in Part II.

Retrieved items:
<item 1>
List of Back to the Future characters
George Douglas McFly (portrayed by Crispin Glover in Back to the Future and by Jeffrey Weissman in Back to the Future Part II and Back to the Future Part III
and voiced by Michael X. Sommers in Back to the Future: The Game) is the father of Marty, Linda and Dave from the union with his wife Lorraine Baines McFly.
Although he is one of the main characters in the first movie, George only makes cameos in Back to the Future Part II and Back to the Future Part III.
</item 1>

<item 2>
Back to the Future Part II
Back to the Future Part II is a 1989 American science fiction film directed by Robert Zemeckis and written by Bob Gale. It is the sequel to the 1985 film Back
to the Future and the second installment in the Back to the Future trilogy. The film stars Michael J. Fox, Christopher Lloyd, Thomas F. Wilson, and Lea
Thompson. In the plot, Marty McFly (Fox) and his friend Dr. Emmett ``Doc ''Brown (Lloyd) travel to 2015, where bully Biff Tannen (Wilson) steals Doc's DeLorean
time machine and uses it to alter history for the worse.
</item 2>

<item 3>
Back to the Future Part II
On October 26, 1985, Dr. Emmett Brown arrives in his flying time machine and persuades Marty McFly and his girlfriend, Jennifer Parker, to come back to the
future with him to help their future children. Biff Tannen witnesses their departure. They arrive on October 21, 2015, where Doc electronically knocks out
Jennifer and leaves her asleep in an alley, explaining that she should not have too much knowledge of future events. He has Marty pose as his own son and
lookalike Marty Jr. to refuse an offer to participate in a robbery with Biff's grandson Griff, thus saving both of Marty's children from prison.
</item 3>

<item 4>
Marty McFly
Marty McFly is the youngest of three children of George McFly and Lorraine Baines-McFly. He has a brother, Dave McFly, and a sister, Linda McFly. In addition,
he has an uncle, Joey, who is serving a prison sentence in 1985 and is denied parole.
</item 4>

<item 5>
List of Back to the Future characters
Marty Jr. and Marlene McFly (both portrayed by Michael J. Fox) are Marty McFly and Jennifer Parker's future fraternal twin son and daughter in Part II.
</item 5>

<item 6>
List of Back to the Future characters
Marty (Jr.) and Marlene McFly (both portrayed by Michael J. Fox) are Marty McFly and Jennifer Parker's future fraternal twin son and daughter in Part II.
</item 6>

<item 7>
Back to the Future
Back to the Future is a 1985 American science - fiction adventure comedy film directed by Robert Zemeckis and written by Zemeckis and Bob Gale. It stars Michael
J. Fox as teenager Marty McFly, who is sent back in time to 1955, where he meets his future parents in high school and accidentally becomes his mother's
romantic interest. Christopher Lloyd portrays the eccentric scientist Dr. Emmett ``Doc ''Brown, Marty's friend who helps him repair the damage to history by
helping Marty cause his parents to fall in love. Marty and Doc must also find a way to return Marty to 1985.
</item 7>

<item 8>
Back to the Future Part II
Back to the Future Part II is a 1989 American science - fiction adventure comedy film directed by Robert Zemeckis and written by Bob Gale. It is the sequel to
the 1985 film Back to the Future and the second installment in the Back to the Future trilogy. The film stars Michael J. Fox, Christopher Lloyd, Thomas F.
Wilson, and Lea Thompson and continues immediately following the original film. After repairing the damage to history done by his previous time travel
adventures, Marty McFly (Fox) and his friend Dr. Emmett ``Doc ''Brown (Lloyd) travel to 2015 to prevent McFly's future son from ending up imprisoned. However,
their presence allows Biff Tannen (Wilson) to steal Doc's DeLorean time machine and travel to 1955, where he alters history by making his younger self wealthy.
</item 8>

<item 9>
Marty McFly
Martin Seamus ``Marty ''McFly is a fictional character and the main protagonist of the Back to the Future trilogy. He is portrayed by actor Michael J. Fox.
Marty also appears in the animated series, where he was voiced by David Kaufman. In the videogame by Telltale Games, he is voiced by A.J. Locascio; in addition,
Fox voiced Marty's future counterparts at the end of the game. In 2008, Marty McFly was selected by Empire magazine as the 12th Greatest Movie Character of All
Time.
</item 9>

<item 10>
List of Back to the Future characters
The character was played by Claudia Wells in Back to the Future. However, Wells was not available to film the sequels for personal reasons, and the role was
recast to Elisabeth Shue although Wells reprised her role as Jennifer in Back to the Future: The Game as a punk rock version of her character. Consequently, the
opening scene of Back to the Future Part II was re-shot with Shue taking Wells' place, rather than using the ending of Back to the Future. In the spin - off
Back to the Future: the Animated Series, Jennifer was voiced by Cathy Cavadini.
</item 10>
=== END ITEM id=c180866418651103 ===
