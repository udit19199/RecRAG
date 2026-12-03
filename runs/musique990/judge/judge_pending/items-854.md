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

=== ITEM id=f9de25dec14a0507 ===
Gold sentences and facts:
Sentence 0: "Desde El Principio" also came to be the duo's final album for the Sony Music Entertainment label, a company they after a series of mergers in various forms had been signed to for some fifteen years (CBS Records Spain, Epic Records Spain, CBS-Epic Spain, eventually a sublabel to Sony Music Spain, today a subsidiary to the multinational Sony BMG Music Entertainment conglomerate). In 2006 Azúcar Moreno returned to their previous label EMI Music for the album "Bailando Con Lola".
  Fact 0.0: 'Desde El Principio' is the duo's final album for the Sony Music Entertainment label.
  Fact 0.1: The duo was signed to the Sony Music Entertainment label lineage for some fifteen years.
  Fact 0.2: That label went through a series of mergers in various forms: CBS Records Spain, Epic Records Spain, CBS-Epic Spain, and then a sublabel of Sony Music Spain.
  Fact 0.3: That label is today a subsidiary of the multinational Sony BMG Music Entertainment conglomerate.
  Fact 0.4: In 2006 Azúcar Moreno returned to their previous label EMI Music.
  Fact 0.5: Azúcar Moreno returned to EMI Music for the album 'Bailando Con Lola' in 2006.
Sentence 1: The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica, California.
  Fact 1.0: The Right Stuff Records is a reissue record label.
  Fact 1.1: The Right Stuff Records was part of EMI.
  Fact 1.2: EMI is now owned by Universal Music Group.
  Fact 1.3: The Right Stuff Records is based out of Santa Monica, California.
Sentence 2: Santa Monica was long inhabited by the Tongva people. Santa Monica was called Kecheek in the Tongva language. The first non-indigenous group to set foot in the area was the party of explorer Gaspar de Portolà, who camped near the present day intersection of Barrington and Ohio Avenues on August 3, 1769. There are two different versions of the naming of the city. One says that it was named in honor of the feast day of Saint Monica (mother of Saint Augustine), but her feast day is actually May 4. Another version says that it was named by Juan Crespí on account of a pair of springs, the Kuruvungna Springs (Serra Springs), that were reminiscent of the tears that Saint Monica shed over her son's early impiety.
  Fact 2.0: Santa Monica was long inhabited by the Tongva people.
  Fact 2.1: Santa Monica was called Kecheek in the Tongva language.
  Fact 2.2: The first non-indigenous group to set foot in the Santa Monica area was the party of explorer Gaspar de Portolà.
  Fact 2.3: Gaspar de Portolà's party camped near the present-day intersection of Barrington and Ohio Avenues.
  Fact 2.4: Gaspar de Portolà's party camped there on August 3, 1769.
  Fact 2.5: There are two different versions of the naming of Santa Monica.
  Fact 2.6: One version says Santa Monica was named in honor of the feast day of Saint Monica (mother of Saint Augustine).
  Fact 2.7: Saint Monica's feast day is actually May 4.
  Fact 2.8: Another version says Santa Monica was named by Juan Crespí.
  Fact 2.9: Juan Crespí named Santa Monica on account of a pair of springs, the Kuruvungna Springs (Serra Springs).
  Fact 2.10: The Kuruvungna Springs were reminiscent of the tears that Saint Monica shed over her son's early impiety.
Sentence 3: Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in 1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
  Fact 3.0: Sony Music Entertainment Inc. is sometimes known as Sony Music or SME.
  Fact 3.1: Sony Music Entertainment Inc. is an American music corporation.
  Fact 3.2: Sony Music Entertainment Inc. is managed and operated by Sony Corporation of America (SCA).
  Fact 3.3: Sony Corporation of America is a subsidiary of Japanese conglomerate Sony Corporation.
  Fact 3.4: In 1929, Sony Music Entertainment was first founded as American Record Corporation (ARC).
  Fact 3.5: In 1938, ARC was renamed Columbia Recording Corporation, following ARC's acquisition by CBS.
  Fact 3.6: In 1966, the company was reorganized to become CBS Records.
  Fact 3.7: In 1987, Sony Corporation of Japan bought the company.
  Fact 3.8: In 1991, Sony Corporation of Japan renamed the company SME.
  Fact 3.9: Sony Music is the world's second largest recorded music company, after Universal Music Group.

Retrieved items:
<item 1>
Planet E Communications
Planet E Communications is an independent electronic music recording label that started in 1991 in Detroit, Michigan. The label is the brainchild of DJ/Producer
Carl Craig. Evolving from Craig’s desire to have creative independence from the major label industry, Planet E would manage, in a short time, to become one of
the most ground-breaking independent labels in the genre. When a number of independent techno camps entered a stage of dormancy, Planet E consistently released
music that mutated the conventional arrangements of the genre. Planet E has gained its burgeoning success by persistently experimenting with sound, expanding
the genre of electronic music beyond the commonplace landscape it has traveled.
</item 1>

<item 2>
Go Down Records
Go Down Records is an independent record label based in Savignano sul Rubicone, Italy. It was founded by Leonardo Cola and Max Ear, also part of the Italian
band OJM.
</item 2>

<item 3>
DeSoto Records
DeSoto Records is an American record label based in Washington, D.C. Founded in 1989, it is run by Bill Barbot and Kim Coletta, both formerly of the band
Jawbox. It was first founded by members of the band Edsel to release their first single, "My Manacles". Jawbox next used the name DeSoto for their first EP. It
has released over 40 records, 7" singles, CDs, and LP vinyl records. It is distributed by Fontana Distribution.
</item 3>

<item 4>
Three Gut Records
Three Gut Records was a Guelph, Ontario, Canada based independent record label. It was founded in 1999 by Lisa Moran and Tyler Clarke Burke as a vehicle for
releasing albums by their friends; it became an influential player in Canadian music with the breakout success of the Constantines' self-titled 2001 release on
the label. Three Gut releases were distributed by Outside Music.
</item 4>

<item 5>
Anla Courtis
Alan Courtis was born in Buenos Aires, Argentina on February 22, 1972. He studied classical guitar, piano, theory and composition. He holds a degree in
Communication Science from the University of Buenos Aires, where he currently runs an annual music workshop. He played electric guitar in diverse bands and in
1993 he co-founded the group Reynols. With this group he has released more than one hundred CDs and vinyls worldwide in labels like Trente Oiseaux, Digital
Narcis, Drone Records, Locust, Sedimental, Beta-Lactam Ring Records, Celebrate Psi Phenomenon, RRR, Audiobot Records, Roaratorio, JDK, Reverse, Matching Head,
American Tapes, Last Visible Dog, Carbon Records, Mikroton, etc.
</item 5>

<item 6>
EmArcy Records
EmArcy Records is a jazz record label founded in 1954 by Mercury Records, and today a European jazz label owned by Universal Music Group. The name is a phonetic
spelling of "MRC", the initials for Mercury Record Company.
</item 6>

<item 7>
Burning Heart Records
Burning Heart Records is an independent record label formed in 1993 in Fagersta, Sweden and currently based in Örebro. It has a close affiliation with
Californian label Epitaph Records, who own the rights to distribute Burning Heart's output in North America. It also started a German office in Berlin in the
end of 2003.
</item 7>

<item 8>
Flip Records (1994)
Flip Records is a Californian record label, started by Jordan Schur in 1994. Flip had distribution deals with other labels including Epic, Elektra and A&M until
Schur was named president of Geffen and issued through Geffen/Interscope. The label is known for the signing of popular nu metal bands such as Limp Bizkit,
Staind, Dope and Cold.
</item 8>

<item 9>
Sony Music
In 1960, Columbia/CBS began negotiations with its main international distributor Philips Records with the goal of CBS starting its own global record company.
Philips' acquisition of Mercury Records in the US in 1961 paved the way for this. CBS only had the rights to the Columbia name in North America; therefore the
international arm founded in 1961 and launched in 1962 utilized the "CBS Records" name only, with Philips Records distributing the label in Europe. CBS's
Mexican record company, Discos Columbia, was renamed Discos CBS by 1963.
</item 9>

<item 10>
Desde El Principio
"Desde El Principio" also came to be the duo's final album for the Sony Music Entertainment label, a company they after a series of mergers in various forms had
been signed to for some fifteen years (CBS Records Spain, Epic Records Spain, CBS-Epic Spain, eventually a sublabel to Sony Music Spain, today a subsidiary to
the multinational Sony BMG Music Entertainment conglomerate). In 2006 Azúcar Moreno returned to their previous label EMI Music for the album "Bailando Con
Lola".
</item 10>
=== END ITEM id=f9de25dec14a0507 ===
