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

=== ITEM id=a48e9f7e07ab5160 ===
Gold sentences and facts:
Sentence 0: The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
  Fact 0.0: The city of San Diego had a population of 1,307,402 according to the 2010 census.
  Fact 0.1: The city of San Diego has a land area of 372.1 square miles (963.7 km2).
  Fact 0.2: The urban area of San Diego extends beyond the administrative city limits.
  Fact 0.3: The urban area of San Diego had a total population of 2,956,746.
  Fact 0.4: The San Diego urban area is the third-largest urban area in California, after the Los Angeles metropolitan area and the San Francisco metropolitan area.
  Fact 0.5: The Los Angeles metropolitan area, the San Francisco metropolitan area, and the Riverside–San Bernardino area form metropolitan areas in California larger than the San Diego metropolitan area.
  Fact 0.6: Those larger metropolitan areas have a total population of 3,095,313 at the 2010 census.
Sentence 1: Pathology is an American death metal band from San Diego, California, formed in 2006 by drummer Dave Astor (previously with The Locust and Cattle Decapitation). The band were signed to Victory Records for an over three-year period, but now are currently signed to Sevared Records, an independent New York-based death metal label.
  Fact 1.0: Pathology is an American death metal band from San Diego, California.
  Fact 1.1: Pathology was formed in 2006.
  Fact 1.2: Pathology was formed by drummer Dave Astor.
  Fact 1.3: Dave Astor was previously with The Locust.
  Fact 1.4: Dave Astor was previously with Cattle Decapitation.
  Fact 1.5: Pathology was signed to Victory Records for an over three-year period.
  Fact 1.6: Pathology is now signed to Sevared Records.
  Fact 1.7: Sevared Records is an independent New York-based death metal label.
Sentence 2: Papa Roach is an American rock band from Vacaville, California, formed in 1993. The original lineup consisted of lead vocalist Jacoby Shaddix, guitarist Jerry Horton, drummer Dave Buckner, bassist Will James, and trombonist Ben Luther.
  Fact 2.0: Papa Roach is an American rock band from Vacaville, California.
  Fact 2.1: Papa Roach was formed in 1993.
  Fact 2.2: The original lineup of Papa Roach included lead vocalist Jacoby Shaddix.
  Fact 2.3: The original lineup of Papa Roach included guitarist Jerry Horton.
  Fact 2.4: The original lineup of Papa Roach included drummer Dave Buckner.
  Fact 2.5: The original lineup of Papa Roach included bassist Will James.
  Fact 2.6: The original lineup of Papa Roach included trombonist Ben Luther.
Sentence 3: Infest is the second studio album and major-label debut by the American rock band Papa Roach. It was released on April 25, 2000 through DreamWorks Records, and became the 20th highest-selling album of 2000 in the United States. The sound of the album is nu metal and rap metal. Many of the album songs contains rapping and hip hop influences. It was certified 3× Platinum in the U.S. on July 18, 2001, and peaked at  5 on the "Billboard" 200 chart. This album earned the band a Grammy nomination for Best New Artist. "Infest" has sold more than seven million copies worldwide with three million in U.S. and is their best-selling album to date.
  Fact 3.0: Infest is the second studio album by Papa Roach.
  Fact 3.1: Infest is the major-label debut of Papa Roach.
  Fact 3.2: Infest was released on April 25, 2000 through DreamWorks Records.
  Fact 3.3: Infest became the 20th highest-selling album of 2000 in the United States.
  Fact 3.4: The sound of Infest is nu metal and rap metal.
  Fact 3.5: Many of the songs on Infest contain rapping and hip hop influences.
  Fact 3.6: Infest was certified 3× Platinum in the U.S. on July 18, 2001.
  Fact 3.7: Infest peaked at 5 on the Billboard 200 chart.
  Fact 3.8: Infest earned Papa Roach a Grammy nomination for Best New Artist.
  Fact 3.9: Infest has sold more than seven million copies worldwide.
  Fact 3.10: Infest has sold three million copies in the U.S.
  Fact 3.11: Infest is Papa Roach's best-selling album to date.

Retrieved items:
<item 1>
Naked City (band)
Naked City was an avant-garde music group led by saxophonist and composer John Zorn. Active primarily in New York City from 1988 to 1993, Naked City was
initiated by Zorn as a "composition workshop" to test the limits of composition (and improvisation) in a traditional rock band lineup. Their music incorporated
elements of jazz, surf, progressive rock, classical, heavy metal, grindcore, country, punk rock, and other genres.
</item 1>

<item 2>
Defunkt
Defunkt is a musical group founded by trombonist/singer Joseph Bowie 1978 in New York City, United States, and still active. Their music touches on elements of
punk rock, funk and jazz.
</item 2>

<item 3>
Blood Stain Child
Blood Stain Child (stylised as BLOOD STAIN CHILD) is a Japanese heavy metal band from the city of Osaka. The band's musical style combines melodic death metal
with electronic and trance. The band formed under the name "Visionquest" (stylised as "VISIONQUEST") in 1999, but changed their name to Blood Stain Child in
2000.
</item 3>

<item 4>
Xenomorph (band)
Xenomorph is a Dutch death metal band formed in 1994 in Leiden, the Netherlands. The band is named after the Xenomorphs, fictional extraterrestrial creatures
created by the Swiss artist H.R. Giger and used in the Alien franchise.
</item 4>

<item 5>
Porno Graffitti
, also known as , are a Japanese rock band from Onomichi (formerly Innoshima), Hiroshima Prefecture, Japan. The band got their name from the album
"Pornograffitti" by the band Extreme. They currently record under the SME Records label, and their agency is Amuse, Inc..
</item 5>

<item 6>
Fischerspooner
Fischerspooner is an electroclash duo and performance troupe formed in 1998 in New York City. The name is a combination of the founders' last names, Warren
Fischer and Casey Spooner.
</item 6>

<item 7>
Pathology (band)
Pathology is an American death metal band from San Diego, California, formed in 2006 by drummer Dave Astor (previously with The Locust and Cattle Decapitation).
The band were signed to Victory Records for an over three-year period, but now are currently signed to Sevared Records, an independent New York-based death
metal label.
</item 7>

<item 8>
Streetlight Manifesto
Streetlight Manifesto is an American Ska punk band from New Brunswick, New Jersey formed in 2002. They released their first album, "Everything Goes Numb", which
was distributed by Victory Records, on August 26, 2003. The band headlined and sold out their first concert at Rutgers University in New Brunswick, New Jersey
on December 9, 2003. Several of Streetlight Manifesto's members were well known in the New Jersey third wave ska community for their roles in past ska punk
bands from that area, primarily Kalnoky's Catch 22 and fellow New Jersey band One Cool Guy.
</item 8>

<item 9>
Infest (album)
Infest is the second studio album and major-label debut by the American rock band Papa Roach. It was released on April 25, 2000 through DreamWorks Records, and
became the 20th highest-selling album of 2000 in the United States. The sound of the album is nu metal and rap metal. Many of the album songs contains rapping
and hip hop influences. It was certified 3× Platinum in the U.S. on July 18, 2001, and peaked at  5 on the "Billboard" 200 chart. This album earned the band a
Grammy nomination for Best New Artist. "Infest" has sold more than seven million copies worldwide with three million in U.S. and is their best-selling album to
date.
</item 9>

<item 10>
Tenement (band)
Tenement is a three piece rock band from Appleton, Wisconsin formed in 2006. They are often associated with the American hardcore punk scene. Their recorded
output has been described as everything from "noise pop" to "fuzz punk", while in a live setting they are often known for experimentation, improvisation, and
high-energy performance. The visual art of singer/guitarist Amos Pitsch is associated with most of their records, as well as several records by other notable
punk and hardcore bands. In 2016, they were included in "Rolling Stone's" "10 Great Modern Punk Bands".
</item 10>
=== END ITEM id=a48e9f7e07ab5160 ===

=== ITEM id=bc793bdfcfef7b6b ===
Gold sentences and facts:
Sentence 0: In 1466, perhaps 40,000 people died of the plague in Paris. During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time. The Black Death ravaged Europe for three years before it continued on into Russia, where the disease was present somewhere in the country 25 times between 1350 to 1490. Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665, reducing its population by 10 to 30% during those years. Over 10% of Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664. Plague occurred in Venice 22 times between 1361 and 1528. The plague of 1576–77 killed 50,000 in Venice, almost a third of the population. Late outbreaks in central Europe included the Italian Plague of 1629–1631, which is associated with troop movements during the Thirty Years' War, and the Great Plague of Vienna in 1679. Over 60% of Norway's population died in 1348–50. The last plague outbreak ravaged Oslo in 1654.
  Fact 0.0: In 1466, perhaps 40,000 people died of the plague in Paris.
  Fact 0.1: During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time.
  Fact 0.2: The Black Death ravaged Europe for three years.
  Fact 0.3: The Black Death continued on into Russia after ravaging Europe.
  Fact 0.4: The plague was present somewhere in Russia 25 times between 1350 and 1490.
  Fact 0.5: Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665.
  Fact 0.6: Plague epidemics reduced London's population by 10 to 30% during those years.
  Fact 0.7: Over 10% of Amsterdam's population died in 1623–25.
  Fact 0.8: Over 10% of Amsterdam's population died again in 1635–36, 1655, and 1664.
  Fact 0.9: Plague occurred in Venice 22 times between 1361 and 1528.
  Fact 0.10: The plague of 1576–77 killed 50,000 in Venice.
  Fact 0.11: The 50,000 people killed by the plague of 1576–77 in Venice were almost a third of Venice's population.
  Fact 0.12: Late outbreaks in central Europe included the Italian Plague of 1629–1631.
  Fact 0.13: The Italian Plague of 1629–1631 is associated with troop movements during the Thirty Years' War.
  Fact 0.14: Late outbreaks in central Europe included the Great Plague of Vienna in 1679.
  Fact 0.15: Over 60% of Norway's population died in 1348–50.
  Fact 0.16: The last plague outbreak ravaged Oslo in 1654.
Sentence 1: Orlando furioso RV 819 (, Teatro San Angelo, Venice 1714) is a three-act opera surviving in manuscript in Antonio Vivaldi's personal library, only partly related to his better known Orlando furioso (RV 728) of 1727. It is a recomposition of an "Orlando furioso" written by Giovanni Alberto Ristori which had been very successfully staged by Vivaldi and his father's "impresa" in 1713, and whose music survives in a few fragments retained in the score of RV 819. Therefore, Vivaldi's first cataloguer Peter Ryom did not assign the opera a RV number, but catalogued it as RV Anh. 84. The libretto was by Grazio Braccioli.
  Fact 1.0: Orlando furioso RV 819 is associated with Teatro San Angelo, Venice, 1714.
  Fact 1.1: Orlando furioso RV 819 is a three-act opera.
  Fact 1.2: Orlando furioso RV 819 survives in manuscript in Antonio Vivaldi's personal library.
  Fact 1.3: Orlando furioso RV 819 is only partly related to Vivaldi's better known Orlando furioso (RV 728).
  Fact 1.4: Vivaldi's better known Orlando furioso (RV 728) dates from 1727.
  Fact 1.5: Orlando furioso RV 819 is a recomposition of an 'Orlando furioso' written by Giovanni Alberto Ristori.
  Fact 1.6: Giovanni Alberto Ristori's Orlando furioso was very successfully staged by Vivaldi and his father's 'impresa' in 1713.
  Fact 1.7: Music from Giovanni Alberto Ristori's Orlando furioso survives in a few fragments retained in the score of RV 819.
  Fact 1.8: Vivaldi's first cataloguer Peter Ryom did not assign the opera a RV number.
  Fact 1.9: Peter Ryom catalogued the opera as RV Anh. 84.
  Fact 1.10: The libretto of Orlando furioso RV 819 was by Grazio Braccioli.
Sentence 2: La fida ninfa ("The Faithful Nymph") is an opera by Antonio Vivaldi to a libretto by Scipione Maffei. The opera was first performed for the opening of the Teatro Filarmonico in Verona on 6 January 1732. Among the arias is "Alma oppressa de sorte crudele" ("Soul oppressed by cruel fate").
  Fact 2.0: La fida ninfa ('The Faithful Nymph') is an opera by Antonio Vivaldi.
  Fact 2.1: La fida ninfa has a libretto by Scipione Maffei.
  Fact 2.2: La fida ninfa was first performed for the opening of the Teatro Filarmonico in Verona.
  Fact 2.3: La fida ninfa was first performed on 6 January 1732.
  Fact 2.4: Among the arias of La fida ninfa is 'Alma oppressa de sorte crudele' ('Soul oppressed by cruel fate').

Retrieved items:
<item 1>
Black Death
In 1466, perhaps 40,000 people died of the plague in Paris. During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time.
The Black Death ravaged Europe for three years before it continued on into Russia, where the disease was present somewhere in the country 25 times between 1350
to 1490. Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665, reducing its population by 10 to 30% during those years. Over 10% of
Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664. Plague occurred in Venice 22 times between 1361 and 1528. The plague of 1576–77
killed 50,000 in Venice, almost a third of the population.
</item 1>

<item 2>
Antonio Vivaldi
Antonio Lucio Vivaldi (Italian: (anˈtɔːnjo ˈluːtʃo viˈvaldi); 4 March 1678 -- 28 July 1741) was an Italian Baroque musical composer, virtuoso violinist,
teacher, and cleric. Born in Venice, he is recognized as one of the greatest Baroque composers, and his influence during his lifetime was widespread across
Europe. He composed many instrumental concertos, for the violin and a variety of other instruments, as well as sacred choral works and more than forty operas.
His best - known work is a series of violin concertos known as the Four Seasons.
</item 2>

<item 3>
Black Death
The Black Death ravaged much of the Islamic world. Plague was present in at least one location in the Islamic world virtually every year between 1500 and 1850.
Plague repeatedly struck the cities of North Africa. Algiers lost 30 to 50 thousand inhabitants to it in 1620–21, and again in 1654–57, 1665, 1691, and 1740–42.
Plague remained a major event in Ottoman society until the second quarter of the 19th century. Between 1701 and 1750, thirty-seven larger and smaller epidemics
were recorded in Constantinople, and an additional thirty-one between 1751 and 1800. Baghdad has suffered severely from visitations of the plague, and sometimes
two-thirds of its population has been wiped out.
</item 3>

<item 4>
Black Death
Late outbreaks in central Europe included the Italian Plague of 1629–1631, which is associated with troop movements during the Thirty Years' War, and the Great
Plague of Vienna in 1679. Over 60% of Norway's population died in 1348–50. The last plague outbreak ravaged Oslo in 1654.
</item 4>

<item 5>
Mandolin
Antonio Vivaldi composed a mandolin concerto (Concerto in C major Op.3 6) and two concertos for two mandolins and orchestra. Wolfgang Amadeus Mozart placed it
in his 1787 work Don Giovanni and Beethoven created four variations of it. Antonio Maria Bononcini composed La conquista delle Spagne di Scipione Africano il
giovane in 1707 and George Frideric Handel composed Alexander Balus in 1748. Others include Giovani Battista Gervasio (Sonata in D major for Mandolin and Basso
Continuo), Giuseppe Giuliano (Sonata in D major for Mandolin and Basso Continuo), Emanuele Barbella (Sonata in D major for Mandolin and Basso Continuo),
Domenico Scarlatti (Sonata n.54 (K.89) in D minor for Mandolin and Basso Continuo), and Addiego Guerra (Sonata in G major for Mandolin and Basso Continuo).
</item 5>

<item 6>
Black Death
In 1348, the plague spread so rapidly that before any physicians or government authorities had time to reflect upon its origins, about a third of the European
population had already perished. In crowded cities, it was not uncommon for as much as 50% of the population to die. The disease bypassed some areas, and the
most isolated areas were less vulnerable to contagion. Monks and priests were especially hard hit since they cared for victims of the Black Death.
</item 6>

<item 7>
Black Death
The Black Death is thought to have originated in the arid plains of Central Asia, where it then travelled along the Silk Road, reaching Crimea by 1343. From
there, it was most likely carried by Oriental rat fleas living on the black rats that were regular passengers on merchant ships. Spreading throughout the
Mediterranean and Europe, the Black Death is estimated to have killed 30 -- 60% of Europe's total population. In total, the plague may have reduced the world
population from an estimated 450 million down to 350 -- 375 million in the 14th century. The world population as a whole did not recover to pre-plague levels
until the 17th century. The plague recurred occasionally in Europe until the 19th century.
</item 7>

<item 8>
Orlando furioso (Vivaldi, 1714)
Orlando furioso RV 819 (, Teatro San Angelo, Venice 1714) is a three-act opera surviving in manuscript in Antonio Vivaldi's personal library, only partly
related to his better known Orlando furioso (RV 728) of 1727. It is a recomposition of an "Orlando furioso" written by Giovanni Alberto Ristori which had been
very successfully staged by Vivaldi and his father's "impresa" in 1713, and whose music survives in a few fragments retained in the score of RV 819. Therefore,
Vivaldi's first cataloguer Peter Ryom did not assign the opera a RV number, but catalogued it as RV Anh. 84. The libretto was by Grazio Braccioli.
</item 8>

<item 9>
La fida ninfa
La fida ninfa ("The Faithful Nymph") is an opera by Antonio Vivaldi to a libretto by Scipione Maffei. The opera was first performed for the opening of the
Teatro Filarmonico in Verona on 6 January 1732. Among the arias is "Alma oppressa de sorte crudele" ("Soul oppressed by cruel fate").
</item 9>

<item 10>
Antonio Squarcialupi
Antonio Squarcialupi (27 March 1416 – 6 July 1480) was an Italian organist and composer. He was the most famous organist in Italy in the mid-15th century.
</item 10>
=== END ITEM id=bc793bdfcfef7b6b ===
