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

=== ITEM id=e1b5991489161a24 ===
Gold sentences and facts:
Sentence 0: Mauro Scocco (born 11 September 1962) is a Swedish pop artist of Italian descent. He has been described as "one of the sharpest songwriters in Sweden". Scocco was the singer for the pop group Ratata (1980–83) transformed into a duo with Johan Ekelund (1983–89). After Ratata, Scocco has continued as a solo artist since. In 2014, he cooperated with Plura Jonsson releasing a joint album as "Mauro & Plura".
  Fact 0.0: Mauro Scocco was born on 11 September 1962.
  Fact 0.1: Mauro Scocco is a Swedish pop artist.
  Fact 0.2: Mauro Scocco is of Italian descent.
  Fact 0.3: Mauro Scocco has been described as 'one of the sharpest songwriters in Sweden'.
  Fact 0.4: Mauro Scocco was the singer for the pop group Ratata (1980–83).
  Fact 0.5: Ratata was transformed into a duo with Johan Ekelund (1983–89).
  Fact 0.6: After Ratata, Mauro Scocco has continued as a solo artist since.
  Fact 0.7: In 2014, Mauro Scocco cooperated with Plura Jonsson, releasing a joint album as 'Mauro & Plura'.
Sentence 1: "Sarah" is a song written and recorded by Mauro Scocco on the 1988 album "Mauro Scocco". The song charted at Svensktoppen for 14 veckor weeks between 7 October 1988-22 January 1989, topping the chart. The single was released in 1988, and topped the Swedish singles chart. Sarah also became the most popular Trackslistan song of 1988.
  Fact 1.0: 'Sarah' is a song written and recorded by Mauro Scocco on the 1988 album 'Mauro Scocco'.
  Fact 1.1: 'Sarah' charted at Svensktoppen for 14 weeks.
  Fact 1.2: 'Sarah' charted at Svensktoppen between 7 October 1988 and 22 January 1989.
  Fact 1.3: 'Sarah' topped the Svensktoppen chart.
  Fact 1.4: The single 'Sarah' was released in 1988.
  Fact 1.5: The single 'Sarah' topped the Swedish singles chart.
  Fact 1.6: 'Sarah' was the most popular Trackslistan song of 1988.

Retrieved items:
<item 1>
Sarah Burney
Sarah Harriet Burney (29 August 1772 – 8 February 1844) was an English novelist, the daughter of musicologist and composer Charles Burney, and half-sister of
the novelist and diarist Frances Burney (Madame d'Arblay). She had some intermittent success with her novels.
</item 1>

<item 2>
Sarah Stewart (author)
Sarah Stewart (born 1939) is an American author of children's books. She is married to David Small and lives in a manor house in Mendon, Michigan.
</item 2>

<item 3>
Sarah (Mauro Scocco song)
"Sarah" is a song written and recorded by Mauro Scocco on the 1988 album "Mauro Scocco". The song charted at Svensktoppen for 14 veckor weeks between 7 October
1988-22 January 1989, topping the chart. The single was released in 1988, and topped the Swedish singles chart. Sarah also became the most popular Trackslistan
song of 1988.
</item 3>

<item 4>
Sarah McLeod
Sarah McLeod (born 18 July 1971) is a New Zealand film and television actress. Her most notable role was in the Peter Jackson films The Lord of the Rings: The
Fellowship of the Ring and The Lord of the Rings: The Return of the King as Rosie Cotton, a female hobbit who marries Samwise Gamgee. Her daughter Maisy played
Rosie and Sam's baby. McLeod also co-starred in the New Zealand soap opera Shortland Street as Cindy Watson from 2008 to 2009.
</item 4>

<item 5>
Sarah Osborne
All three women were considered social outcasts, albeit for different reasons. Tituba was an enslaved woman for Samuel Parris and his family; she and Sarah Good
were both poor women, whereas Osborne was not. Osborne had not attended church in almost three years due to a long illness, and was still dealing with legal
issues with the Putnam family. The accusations against Osborne likely were the product of powerful suggestions from the Putnam family. The warrant for Sarah
Osborne's arrest was written for March 1, 1692. She was to be placed in the Boston jails for the duration of her examinations and trials and was sent to Boston
along with Tituba and Sarah Good on March 7th, 1692. During her examinations, she claimed she was innocent and denied being involved with evil spirits or
hurting the children. She did not confess, nor did she accuse anyone else. This contrasts Tituba's account, who confessed to witchcraft and claimed that Osborne
and Sarah Good participated in witchcraft with her. Osborne died in jail on May 10, 1692, believed to have been 49 years of age.
</item 5>

<item 6>
Sarah
Sarah or Sara is a matriarch in the Hebrew Bible, who is the wife of Abraham and the mother of Isaac. She is described once as Abraham's sister, and another
time as his half -- sister, each in a context where Abraham is dealing with a ruler whom Abraham fears will take her.
</item 6>

<item 7>
Clara Morris
Clara Morris (March 17, 1849 – November 20, 1925) (her birth date is sometimes given as 1846/48) was an American actress.
</item 7>

<item 8>
The Incredible Sarah
The Incredible Sarah is a 1976 British drama film directed by Richard Fleischer and starring Glenda Jackson. It presents a dramatization of the acting career of
Sarah Bernhardt.
</item 8>

<item 9>
Graph query row:
person: Roza Eskenazi
birth_date: ['1910', 'sometime between 1895 and 1897']
</item 9>

<item 10>
Roza Eskenazi
Eskenazi was born Sarah Skinazi to an impoverished Sephardic Jewish family in Istanbul, in the Constantinople Vilayet of the Ottoman Empire. Throughout her
career she hid her real date of birth, and claimed to have been born in 1910. In fact, she was at least a decade older, and was likely born sometime between
1895 and 1897. Her father, Avram Skinazi, was a rag dealer. In addition to Roza, he and his wife Flora had two sons, Nisim, the eldest, and Sami.
</item 10>
=== END ITEM id=e1b5991489161a24 ===
